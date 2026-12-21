"""Discover factorized syntax families from verified source, without lesson identifiers.

Programs are grouped by overlapping local syntax. An alignment of the component
with a central member gives reusable fixed context and alternative spans. Equal
partitions of the demonstrations imply a single linked decision at multiple sites.
Only multiply supported choices survive. No prompt or instance-id index is stored.
"""

import ast
import difflib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .construct_projection import matrix, normalize, phrases, scale, vocabulary
from .construct_structure import code_shape
from .induction_codec import encode_arguments
from .program_model import lex
from .program_provenance import structural


def canonical(source):
    form = encode_arguments(source)
    if form is None:
        raise ValueError("no unambiguous solve function")
    return ast.unparse(ast.parse(form))


def tokens(source):
    return lex(canonical(source))


def cluster(programs, minimum=0.68, size=6):
    """Assign code to nearby medoids without using names, task ids or prompts."""
    signals = []
    for seq in programs:
        words = [token.strip() or "@" for token in seq]
        signals.append(Counter("\x1f".join(words[i : i + 5]) for i in range(len(words) - 4)))
    table = vocabulary(signals, 4096)
    if not table:
        return
    x = F.normalize(matrix(signals, table).sqrt_())
    gram = x @ x.T
    near = gram.ge(minimum)
    free = torch.ones(len(programs), dtype=torch.bool)
    while free.any():
        degree = (near & free[None, :]).sum(1)
        degree.masked_fill_(~free, 0)
        pivot = int(degree.argmax())
        if int(degree[pivot]) < size:
            return
        group = torch.where(near[pivot] & free)[0]
        # The most central item maximises stable anchors at the alignment step.
        central = int(group[gram[group][:, group].sum(1).argmax()])
        yield [central, *(v for v in group.tolist() if v != central)]
        free[group] = False


def align(rows):
    """Partition by subsequences shared by *every* program in the component."""
    pivot = rows[0]
    maps = []
    shared = set(range(len(pivot)))
    for seq in rows:
        blocks = difflib.SequenceMatcher(None, pivot, seq, autojunk=False).get_matching_blocks()
        loc = {i + s: j + s for i, j, n in blocks for s in range(n)}
        maps.append(loc)
        shared.intersection_update(loc)
    start = [0] * len(rows)
    columns = []
    fixed = []
    for anchor in [*sorted(shared), len(pivot)]:
        ends = [m.get(anchor, len(r)) for m, r in zip(maps, rows, strict=True)]
        if ends != start:
            if fixed:
                columns.append(["".join(fixed)] * len(rows))
                fixed = []
            columns.append(["".join(r[a:b]) for r, a, b in zip(rows, start, ends, strict=True)])
        if anchor < len(pivot):
            fixed.append(pivot[anchor])
        start = [v + 1 for v in ends]
    if fixed:
        columns.append(["".join(fixed)] * len(rows))
    if ["".join(row) for row in zip(*columns, strict=True)] != ["".join(r) for r in rows]:
        raise ValueError("failed alignment")
    return columns


def supported(columns, minimum=2):
    """A choice supported by multiple prompts for one program still counts once."""
    if minimum < 2:
        raise ValueError("need at least two distinct supporting programs")
    ids = list(range(len(columns[0])))
    while ids:
        counts = [Counter(col[i] for i in ids) for col in columns]
        fresh = [
            i
            for i in ids
            if all(bag[col[i]] >= minimum for col, bag in zip(columns, counts, strict=True))
        ]
        if fresh == ids:
            break
        ids = fresh
    return ids


def partition(values):
    d = {}
    return tuple(d.setdefault(v, len(d)) for v in values)


@dataclass
class Grammar:
    # Each entry is either fixed syntax or a decision index and its alternative pieces.
    pattern: list
    widths: list

    def apply(self, choices):
        if len(choices) != len(self.widths):
            raise ValueError("incomplete derivation")
        if any(not 0 <= v < n for v, n in zip(choices, self.widths, strict=True)):
            raise ValueError("invalid alternative")
        return "".join(
            part if isinstance(part, str) else part[1][choices[part[0]]] for part in self.pattern
        )

    def decode(self, scores):
        chosen = []
        certainty = []
        for r in scores.split(self.widths):
            value, index = r.topk(2)
            chosen.append(int(index[0]))
            certainty.append(float(value[0] - value[1]))
        return self.apply(chosen), min(certainty)


def grammar(columns, ids):
    """Link all locations that co-vary one-to-one on retained examples."""
    axes = {}
    pattern = []
    for column in columns:
        values = [column[i] for i in ids]
        pieces = list(dict.fromkeys(values))
        if len(pieces) == 1:
            if pattern and isinstance(pattern[-1], str):
                pattern[-1] += pieces[0]
            else:
                pattern.append(pieces[0])
            continue
        a = partition(values)
        key = axes.setdefault(a, len(axes))
        pattern.append((key, pieces))
    if len(axes) < 2:
        # Do not learn a single switch selecting an entire prior implementation.
        return None, ()
    widths = [max(a) + 1 for a in axes]
    return Grammar(pattern, widths), list(zip(*axes, strict=True))


def derive(examples, minimum=0.68):
    rows = [tokens(e.source) for e in examples]
    if len(set(e.label for e in examples)) != len(rows):
        raise ValueError("support must count structurally distinct programs")
    for component in cluster(rows, minimum):
        columns = align([rows[i] for i in component])
        ids = supported(columns)
        if len(ids) < 5:
            continue
        syntactic, choices = grammar(columns, ids)
        if not syntactic:
            continue
        keep = [component[i] for i in ids]
        if any(
            structural(syntactic.apply(c)) != examples[j].label
            for j, c in zip(keep, choices, strict=True)
        ):
            raise ValueError("invalid derivation")
        yield syntactic, keep, choices


def ridge(texts, labels, cap):
    """Only positive evidence coefficients, supported phrase features and scales persist."""
    grams = [phrases(q) for q in texts]
    table = vocabulary(grams, cap)
    x = matrix(grams, table)
    scales = scale(x)
    x = normalize(x, scales)
    if x.size(0) <= x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(0.085)
        weights = x.T @ torch.cholesky_solve(labels, torch.linalg.cholesky(gram))
    else:
        gram = x.T @ x
        gram.diagonal().add_(0.085)
        weights = torch.cholesky_solve(x.T @ labels, torch.linalg.cholesky(gram))
    if not weights.isfinite().all():
        raise ArithmeticError("invalid fit")
    return dict(table=table, scales=scales, weights=weights)


def score(mapping, texts):
    x = matrix([phrases(q) for q in texts], mapping["table"])
    return normalize(x, mapping["scales"]) @ mapping["weights"]


def factors(data, choices, rows, grammar):
    questions = []
    targets = []
    for i, cs in zip(data, choices, strict=True):
        for q in rows[i].statements:
            questions.append(q)
            targets.append(cs)
    flags = torch.tensor(targets)
    labels = torch.cat([F.one_hot(flags[:, i], w) for i, w in enumerate(grammar.widths)], dim=1).float()
    # Center each categorical variable over historical examples to give rarer alternatives a chance.
    params = ridge(questions, labels - labels.mean(0, keepdim=True), 2048)
    return dict(grammar=vars(grammar), params=params)


def fit(rows, minimum=0.68):
    programs = list(derive(rows, minimum))
    if len(programs) < 2:
        raise ValueError("too few distinct grammars")
    index = {}
    modules = []
    for j, (g, keep, choices) in enumerate(programs):
        modules.append(factors(keep, choices, rows, g))
        index.update({i: j for i in keep})
    samples = [(q, index.get(i, len(modules))) for i, p in enumerate(rows) for q in p.statements]
    questions, categories = zip(*samples, strict=True)
    policy = ridge(questions, F.one_hot(torch.tensor(categories), len(modules) + 1).float(), 3072)
    stats = dict(
        rows=len(rows),
        questions=len(questions),
        participating=len(index),
        grammars=len(programs),
        coefficients=policy["weights"].numel() + sum(m["params"]["weights"].numel() for m in modules),
        axes=sum(len(g.widths) for g, _, _ in programs),
        choices=sum(sum(g.widths) for g, _, _ in programs),
        possible=sum(math.prod(g.widths) for g, _, _ in programs),
    )
    return dict(policy=policy, modules=modules), stats


@torch.inference_mode()
def propose(model, texts):
    coarse = score(model["policy"], texts)
    values, picks = coarse.topk(2, dim=-1)
    selected = defaultdict(list)
    for i, k in enumerate(picks[:, 0].tolist()):
        if k < len(model["modules"]):
            selected[k].append(i)
    out = [(None, 0.0)] * len(texts)
    for k, ids in selected.items():
        sub = model["modules"][k]
        grammar = Grammar(**sub["grammar"])
        local = score(sub["params"], [texts[i] for i in ids])
        for i, weights in zip(ids, local, strict=True):
            code, certainty = grammar.decode(weights)
            if code_shape(code).valid:
                out[i] = (code, min(float(values[i, 0] - values[i, 1]), certainty))
    return out
