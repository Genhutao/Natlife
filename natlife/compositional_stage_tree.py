"""Learn a product of program grammar decisions from known working demonstrations.

Parse the AST and factor its unparsed body into structural lines. A shared
layout is only admitted when it appears in multiple distinct functions. Each
varying production must also have multiple witnesses. Equivalent partitions of
different slots are tied to avoid generating a definition without its use.
The fitted weights have no prompt index or complete program lookup.
"""

import ast
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch

from .construct_projection import matrix, normalize, phrases, scale, vocabulary
from .construct_structure import code_shape
from .induction_codec import encode_arguments
from .induction_sections import canonical_intent


def units(source):
    normal = encode_arguments(source)
    if not normal:
        return
    tree = ast.parse(normal)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return
    fn = tree.body[0]
    if fn.name != "solve" or fn.decorator_list:
        return
    program = ast.unparse(tree)
    tree = ast.parse(program)
    rows = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            if node.lineno in rows:
                return
            rows[node.lineno] = type(node).__name__
    form = []
    parts = []
    for i, line in enumerate(program.splitlines(), 1):
        if not line.strip():
            continue
        s = line.lstrip()
        indent = len(line) - len(s)
        kind = rows.get(i)
        if kind is None:
            if not s.startswith(("else:", "elif ", "except", "finally:")):
                return
            kind = "extra_" + s.split()[0].rstrip(":")
        form.append((indent, kind))
        parts.append(s)
    if len(form) < 3 or form[0] != (0, "FunctionDef"):
        return
    return (len(fn.args.args), tuple(form)), tuple(parts)


def join(form, parts):
    return "\n".join(" " * j + value for (j, _), value in zip(form[1], parts, strict=True))


def supported(records, minimum):
    if minimum < 2:
        raise ValueError("insufficient witnesses")
    good = set(records)
    while good:
        counts = Counter((i, part) for row in good for i, part in enumerate(row))
        keep = {row for row in good if all(counts[i, v] >= minimum for i, v in enumerate(row))}
        if keep == good:
            return sorted(good)
        good = keep
    return []


def ties(rows):
    # Group positions with bijective choices (e.g. set initialization and .add).
    aligned = defaultdict(list)
    for i, col in enumerate(zip(*rows, strict=True)):
        variants = {}
        signature = tuple(variants.setdefault(v, len(variants)) for v in col)
        if len(variants) > 1:
            aligned[signature].append(i)
    return [tuple(v) for v in aligned.values()]


def extraction(rows, support=2):
    partitions = defaultdict(dict)
    seen = set()
    for row in rows:
        if row.label in seen:
            continue
        seen.add(row.label)
        unit = units(row.source)
        if unit is None:
            continue
        form, values = unit
        partitions[form].setdefault(values, []).extend(row.statements)
    for form, table in sorted(partitions.items()):
        valid = supported(table, support)
        if len(valid) < 2 * support:
            continue
        groups = ties(valid)
        if len(groups) < 2:
            continue
        variants = []
        pattern = list(valid[0])
        for indices in groups:
            options = sorted({tuple(v[i] for i in indices) for v in valid})
            variants.append((indices, options))
            for i in indices:
                pattern[i] = None
        yield form, pattern, variants, {k: table[k] for k in valid}


def features(s):
    # Keep variable equality across occurrences without lexical dependence on names.
    return phrases(canonical_intent(s))


@dataclass
class Grammar:
    vocab: dict
    scale: torch.Tensor
    frames: list
    maps: torch.Tensor
    gate: float = 0.0

    def logits(self, texts):
        x = normalize(matrix([features(s) for s in texts], self.vocab), self.scale)
        return x @ self.maps

    def generate(self, texts, *, shared=True, topk=4, intervene=False):
        scores = self.logits(texts)
        n = len(self.frames)
        for logits in scores:
            values, best = torch.topk(logits[:n], min(n, topk + 1))
            emitted = False
            for j, ix in enumerate(best[:topk].tolist()):
                form, base, heads = self.frames[ix]
                selected = list(base)
                strength = float(values[j])
                frame_gap = strength - float(values[j + 1]) if j + 1 < len(values) else strength
                ambiguity = math.inf
                for head, (indices, options, local, global_ids) in enumerate(heads):
                    view = logits[local : local + len(options)]
                    if shared:
                        # A second read pools the same productions across different layouts.
                        prior = logits[torch.tensor(global_ids)].mean(-1)
                        view = view + 0.15 * prior
                    vals, order = torch.topk(view, 2)
                    chosen = int(order[int(intervene and head == 0)])
                    ambiguity = min(ambiguity, float(vals[0] - vals[1]))
                    for loc, value in zip(indices, options[chosen], strict=True):
                        selected[loc] = value
                candidate = join(form, selected)
                if code_shape(candidate).valid:
                    margin = min(ambiguity, frame_gap) if j == 0 else -1.0
                    yield candidate, margin, len(heads), j
                    emitted = True
                    break
            if not emitted:
                yield "", -1.0, 0, -1


def fit(records, support=2, capacity=4096):
    learned = list(extraction(records, support))
    if len(learned) < 2:
        raise ValueError("need at least two reusable layouts")
    offset = len(learned)
    goods = []
    frames = []
    shared = {}
    for index, (form, base, groups, pool) in enumerate(learned):
        heads = []
        for indices, options in groups:
            ids = [[shared.setdefault(part, len(shared)) for part in c] for c in options]
            heads.append((indices, options, offset, ids))
            offset += len(options)
        frames.append((form, base, heads))
        for row, questions in pool.items():
            targets = [index]
            raw = set()
            for indices, options, begin, ids in heads:
                k = options.index(tuple(row[i] for i in indices))
                targets.append(begin + k)
                raw.update(ids[k])
            goods.append((questions, targets, raw))
    for _, _, heads in frames:
        for _, _, _, ids in heads:
            for z in ids:
                z[:] = [offset + i for i in z]
    total = offset + len(shared)
    xs = []
    source = []
    y = torch.zeros(len(goods), total)
    for j, (texts, targets, raw) in enumerate(goods):
        xs.extend(features(t) for t in texts)
        source.extend([j] * len(texts))
        y[j, targets + [offset + i for i in raw]] = 1
    vocab = vocabulary(xs, capacity)
    x = matrix(xs, vocab)
    sx = scale(x)
    x = normalize(x, sx)
    # Solve on the smaller axis. Projecting the right side in two stages
    # avoids materialising a target copied for each rephrasing.
    if x.size(0) <= x.size(1):
        gram = x @ x.T
        gram.diagonal().add_(0.08)
        target = torch.cholesky_solve(y[source], torch.linalg.cholesky(gram))
        learned = x.T @ target
    else:
        gram = x.T @ x
        gram.diagonal().add_(0.08)
        learned = torch.cholesky_solve(x.T @ y[source], torch.linalg.cholesky(gram))
    if not torch.isfinite(learned).all():
        raise ArithmeticError("nonfinite coefficients")
    metadata = dict(
        programs=len(goods),
        questions=len(xs),
        layouts=len(frames),
        output_channels=total,
        shared=len(shared),
        coefficients=learned.numel(),
        distinct_choices=sum(len(h) for _, _, h in frames),
        max_choices=max(len(h) for _, _, h in frames),
    )
    return Grammar(vocab, sx, frames, learned), metadata
