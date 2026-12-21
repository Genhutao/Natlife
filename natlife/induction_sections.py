"""Transfer intentions independently to the setup, update and output of a program.

This selector never sees lexical probabilities emitted by either writer. It
predicts several local, normalized syntax distributions directly from a
question with stable identifier addresses. The input-role predictor supplies
separate evidence about argument count and use. No program or question table
is stored. Calibration only uses original training manifest rows.
"""

import ast
import json
import re
import time
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .construct_projection import (
    fragments,
    matrix,
    normalize,
    phrases,
    scale,
    vocabulary,
)
from .continual import digest
from .induction_codec import ARGS, ITEM_BITS, function, signature
from .induction_interface import VARIABLE
from .induction_rank import Rater, checkpoint, fit, interface, read_writer
from .program_model import lex

PARTS = ("whole", "setup", "tail", "return", "operations")
AXES = (*PARTS, "argc", "argument_roles", "result_shape")


def canonical_intent(text):
    """Stabilize identifier mentions in Chinese specifications; retain English prose."""
    if not re.search(r"[\u4e00-\u9fff]", text):
        return text
    table = {}

    def transform(m):
        name = m.group()
        return "_" + str(table.setdefault(name, len(table))) + "_"

    return VARIABLE.sub(transform, text)


def micro(tokens):
    seq = [tok.strip() or "@" for tok in tokens]
    return Counter("\x1f".join(seq[j : j + n]) for n in (1, 2, 3) for j in range(len(seq) - n + 1))


def describe(source):
    fn = function(source)
    if fn is None:
        raise ValueError("entry point required")
    lines = source.splitlines(keepends=True)
    # Two views overlap by a statement, preserving the value binding at the cut.
    n = len(fn.body)
    border = fn.body[min(n - 1, round(0.68 * n))].lineno - 1
    earlier = "".join(lines[: border + 1])
    later = "".join(lines[border:])
    outputs = Counter()
    ops = Counter()
    for node in ast.walk(fn):
        if isinstance(node, ast.Return):
            outputs.update(micro(lex(ast.unparse(node))))
        name = type(node).__name__
        if isinstance(
            node, (ast.Call, ast.Compare, ast.BoolOp, ast.AugAssign, ast.BinOp, ast.IfExp, ast.Subscript)
        ):
            cls = name + "/"
            for elem in ast.iter_child_nodes(node):
                if isinstance(elem, ast.Name):
                    ops[cls + elem.id] += 1
                elif isinstance(elem, ast.Attribute):
                    ops[cls + "." + elem.attr] += 1
                elif isinstance(elem, ast.Constant):
                    ops[cls + str(elem.value)[:12]] += 1
                else:
                    ops[cls + type(elem).__name__] += 1
    return [fragments(source), micro(lex(earlier)), micro(lex(later)), outputs, ops]


def unit(items, table, scale_vector):
    return normalize(matrix(items, table), scale_vector)


def learn(training):
    questions = []
    ground = []
    pieces = []
    for j, p in enumerate(training):
        questions.extend(phrases(canonical_intent(t)) for t in p.statements)
        ground.extend([j] * len(p.statements))
        pieces.append(describe(p.form))
    vocab = vocabulary(questions, 4096)
    q = matrix(questions, vocab)
    qscale = scale(q)
    q = normalize(q, qscale)
    gram = q.T @ q
    gram.diagonal().add_(0.08)
    inverse = torch.cholesky_solve(q.T, torch.linalg.cholesky(gram))
    del gram, q
    # Average all query contributions for each source before applying the
    # output distribution, avoiding repeated copies of the same target.
    weighted = inverse.new_zeros((inverse.size(0), len(training)))
    weighted.index_add_(1, torch.tensor(ground), inverse)
    del inverse
    outputs = []
    for i, cap in enumerate((2048, 1024, 1024, 896, 896)):
        rows = [s[i] for s in pieces]
        table = vocabulary(rows, cap)
        y = matrix(rows, table)
        weights = scale(y)
        matrix_out = weighted @ normalize(y, weights)
        if not matrix_out.isfinite().all():
            raise RuntimeError("nonfinite projection")
        outputs.append((table, weights, matrix_out))
    return dict(vocabulary=vocab, scale=qscale, maps=outputs)


class Sections(Rater):
    def intent(self, texts):
        info = self.projection
        features = [phrases(canonical_intent(t)) for t in texts]
        x = unit(features, info["vocabulary"], info["scale"])
        return [F.normalize(x @ w) for _, _, w in info["maps"]]

    def evidence(self, texts, programs):
        expected = self.intent(texts)
        roles = self.pointer.infer(texts)
        return self.match(expected, roles, programs)

    def match(self, expected, interface, programs):
        details = [describe(s) for s in programs]
        head, roles, _ = interface
        channels = []
        for j, (table, weights, _) in enumerate(self.projection["maps"]):
            known = unit([d[j] for d in details], table, weights)
            channels.append(expected[j] @ known.T)
        counts, tags = zip(*(signature(src) for src in programs), strict=True)
        labels = torch.tensor(counts) - 1
        channels.append(head.log_softmax(1)[:, labels])
        truth = torch.tensor(tags, dtype=torch.float)
        mid = ARGS * ITEM_BITS
        for left, right in ((0, mid), (mid, truth.size(1))):
            a = roles[:, left:right]
            b = truth[:, left:right]
            positive = F.logsigmoid(a) @ b.T / b.sum(1).clamp_min(1)
            negative = F.logsigmoid(-a) @ (1 - b).T / (1 - b).sum(1).clamp_min(1)
            channels.append(positive + negative)
        return torch.stack(channels, -1)

    def read(self, texts):
        from .induction_codec import pack

        memory = self.net.read(*pack([self.codec.question(q) for q in texts]))
        return memory, self.pointer.infer(texts), self.intent(texts)

    def score(self, prepared, i, programs):
        _, (argc, roles, names), x = prepared
        evidence = self.match(
            [v[i : i + 1] for v in x], (argc[i : i + 1], roles[i : i + 1], None), programs
        )
        return evidence[0] @ self.weights


@torch.no_grad()
def internal(model, rows):
    texts = []
    labels = []
    rng = Random(6349)
    for j, row in enumerate(rows):
        some = rng.sample(row.statements, min(2, len(row.statements)))
        texts.extend(some)
        labels.extend([j] * len(some))
    scores = model.evidence(texts, [p.form for p in rows])
    contrasts = []
    for i, truth in enumerate(labels):
        neighbors = scores[i, :, : len(PARTS)].mean(1).argsort(descending=True).tolist()
        ids = [truth] + [x for x in neighbors if x != truth][:9]
        contrasts.append(scores[i, ids])
    return torch.stack(contrasts)


def accuracy(scores, coeff):
    logits = scores @ coeff
    return dict(
        total=len(logits),
        best=int(logits.argmax(1).eq(0).sum()),
        whole=int(scores[:, :, 0].argmax(1).eq(0).sum()),
        mean=int(scores[:, :, : len(PARTS)].mean(2).argmax(1).eq(0).sum()),
        nll=float(-logits.log_softmax(1)[:, 0].mean()),
    )


def train():
    from .induction_train import corpus
    from .program_provenance import fingerprint

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t = time.monotonic()
    writer, codec, meta = read_writer("writer")
    pointer, other = interface(meta)
    training, held = corpus()
    expected = fingerprint(json.dumps([(p.source, p.statements) for p in training], ensure_ascii=False))
    if expected != meta["training"]:
        raise ValueError("changed historical stream")
    maps = learn(training)
    print("learned", len(training), len(maps["vocabulary"]), flush=True)
    engine = Sections(writer, codec, pointer, maps)
    calibration = [p for p in held if int(p.label, 16) // 10 % 4]
    verification = [p for p in held if not int(p.label, 16) // 10 % 4]
    sample = internal(engine, calibration)
    coeff = fit(sample)
    audit = internal(engine, verification)
    dest = ROOT / "adapters/induction_sections.pt"
    tmp = dest.with_suffix(".pending")
    torch.save(dict(projection=maps, weights=coeff), tmp)
    tmp.replace(dest)
    info = dict(
        training=expected,
        count=len(training),
        pointer=other["sha256"],
        writer=meta["sha256"],
        held=len(verification),
        calibration=len(calibration),
        fit=accuracy(sample, coeff),
        audit=accuracy(audit, coeff),
        weights=dict(zip(AXES, coeff.tolist(), strict=True)),
        source=digest(ROOT / "induction_sections.py"),
        learned=sum(w.numel() for _, _, w in maps["maps"]),
        sha256=digest(dest),
        seconds=round(time.monotonic() - t, 2),
    )
    (ROOT / "results/induction_sections.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print(info, flush=True)


def load():
    from .construct_decode import load_construct
    from .induction_decode import Composer

    net, codec, meta = read_writer("writer")
    pointer, other = interface(meta)
    state, stats = checkpoint("sections")
    if (
        stats["writer"] != meta["sha256"]
        or stats["pointer"] != other["sha256"]
        or stats["source"] != digest(ROOT / "induction_sections.py")
    ):
        raise ValueError("unexpected section weights")
    previous, parent = load_construct()
    return (
        Composer(Sections(net, codec, pointer, state["projection"], state["weights"]), previous),
        stats,
        parent,
    )


if __name__ == "__main__":
    train()
