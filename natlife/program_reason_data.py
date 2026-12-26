"""Training-only semantic labels, contrast pairs and reproducible split manifests."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from random import Random

import torch

from .program_actions import Invalid
from .program_actions_run import hashed
from .program_binder import pad, trace
from .program_binder_fit import prepare, teaching
from .program_reason_course import additions


def training(pilot):
    extra = list(additions(pilot))
    if pilot:
        old, info = [], None
    else:
        old, info, _ = teaching()
    all_rows = old + extra
    manifest = {
        "pilot": pilot,
        "inherited": info,
        "added": hashed(extra),
        "families": dict(Counter(t for _, _, t in extra)),
        "rows": len(all_rows),
        "training": hashed(all_rows),
    }
    return all_rows, manifest


def operation(node):
    if isinstance(node, ast.Call):
        return (
            "call."
            + getattr(node.func, "id", getattr(node.func, "attr", "local")).split("_")[
                0
            ]
        )
    if isinstance(node, ast.Compare):
        return "test." + ".".join(type(o).__name__ for o in node.ops)
    if isinstance(node, (ast.BinOp, ast.BoolOp, ast.AugAssign, ast.UnaryOp)):
        return type(node).__name__ + "." + type(node.op).__name__
    if isinstance(node, ast.Name):
        return "arg" if node.id.startswith("a") else "local"
    return type(node).__name__


def names(node):
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def semantic_witness(canonical):
    """Abstract use-def chains and guarded operations, with no literal or identity labels."""
    root = ast.parse(canonical).body[0]
    origins = {a.arg: {"input." + str(i)} for i, a in enumerate(root.args.args)}
    features = set()

    def readings(node):
        return set().union(*(origins.get(k, set()) for k in names(node)))

    def bind(target, source, values):
        if isinstance(target, ast.Name):
            origins[target.id] = values | {source}
        if isinstance(target, (ast.Tuple, ast.List)):
            for inner in target.elts:
                bind(inner, source, values)

    def visit(node, guards=()):
        op = operation(node)
        if isinstance(node, (ast.expr, ast.stmt, ast.comprehension)):
            features.add(("op", op))
            for guard in guards:
                features.add(("guard", guard, op))
            if isinstance(
                node,
                (
                    ast.Return,
                    ast.Compare,
                    ast.AugAssign,
                    ast.Call,
                    ast.Subscript,
                    ast.BinOp,
                ),
            ):
                for producer in readings(node):
                    features.add(("uses", producer, op))
            for field, content in ast.iter_fields(node):
                children = content if isinstance(content, list) else [content]
                for child in children:
                    if isinstance(child, ast.expr):
                        features.add(("edge", op, field, operation(child)))
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            visit(node.test, guards)
            for key in ("body", "orelse"):
                branch = getattr(node, key)
                for child in branch if isinstance(branch, list) else [branch]:
                    visit(child, guards + ((key, operation(node.test)),))
            return
        if isinstance(node, (ast.For, ast.comprehension)):
            bind(node.target, "element." + operation(node.iter), readings(node.iter))
        for child in ast.iter_child_nodes(node):
            visit(child, guards)
        if isinstance(node, ast.Assign):
            incoming = readings(node.value)
            for target in node.targets:
                bind(target, operation(node.value), incoming)
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            bind(
                node.target,
                op,
                origins.get(node.target.id, set()) | readings(node.value),
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
        ):
            key = node.func.value.id
            if key in origins:
                origins[key] = origins[key] | readings(node) | {op}

    for stmt in root.body:
        visit(stmt)
    return features


def siblings(data):
    """Adjacent derivations in an arity partition are plausible but wrong drafts."""
    paths = [tuple(r[2].tolist()) for r in data["rows"]]
    pools = defaultdict(list)
    for i, p in enumerate(paths):
        pools[p[0]].append(i)
    pairs = [[] for _ in paths]
    for indexes in pools.values():
        indexes.sort(key=paths.__getitem__)
        for j, i in enumerate(indexes):
            pairs[i] = [n for n in indexes[max(0, j - 3) : j + 4] if n != i]
    return pairs


def compile_course(train, info):
    data = prepare(train, info)
    seen = set()
    positives = []
    counts = Counter()
    rejected = Counter()
    for src, family in dict.fromkeys((s, f) for _, s, f in train):
        try:
            canonical, events, _ = trace(src)
        except Invalid:
            rejected[family] += 1
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        _, _, targets, _, i = data["rows"][len(positives)]
        if i != len(positives) or [
            data["spec"]["symbols"][j] for j in targets.tolist()
        ] != [e[2] for e in events]:
            raise ValueError("semantic alignment drift")
        tags = semantic_witness(canonical)
        positives.append(tags)
        counts.update(sorted(tags, key=repr))
    if len(positives) != len(data["rows"]) or rejected["reason_course"]:
        raise ValueError(("unsupported course", dict(rejected)))
    keys = [a for a, n in counts.most_common(768) if 1 < n < len(positives)]
    if not keys:
        raise ValueError("no shared semantic labels")
    index = {k: i for i, k in enumerate(keys)}
    labels = torch.zeros((len(positives), len(keys)))
    for j, group in enumerate(positives):
        labels[j, [index[key] for key in group if key in index]] = 1
    weights = ((len(positives) - labels.sum(0)) / labels.sum(0)).sqrt().clamp(1, 8)
    data["attributes"] = labels
    data["positive"] = weights
    data["pairs"] = siblings(data)
    data["drafts"] = [
        torch.cat((y[:, None], state[:, 1:4].long()), dim=1)
        for _, state, y, _, _ in data["rows"]
    ]
    data["stats"].update(
        semantic_count=len(keys),
        semantic_digest=hashed(keys),
        positives=hashed(
            [sorted(index[a] for a in k if a in index) for k in positives]
        ),
        discarded=dict(rejected),
    )
    del data["labels"], data["edge_weights"]
    return data


def batches(data, rng: Random, size, epoch, total):
    rows = sorted(data["rows"], key=lambda r: len(r[2]) + rng.randrange(22))
    chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
    rng.shuffle(chunks)
    for pack in chunks:
        forms, states, targets, marks, ids = zip(*pack, strict=True)
        prompts = pad([rng.choice(choices) for choices in forms])
        alternate = []
        for i in ids:
            group = data["pairs"][i]
            j = rng.choice(group) if group and rng.random() < 0.68 else i
            alternate.append(j)
        wrong = torch.tensor(
            [float(i != j) for i, j in zip(ids, alternate, strict=True)]
        )
        x = pad(states)
        if epoch <= total * 0.8:
            mask = (torch.rand(x[:, :, 0].shape) < 0.03) & x[:, :, 0].gt(1)
            x[:, :, 0].masked_fill_(mask, 0)
        yield (
            prompts,
            x,
            pad(targets),
            pad(marks),
            data["attributes"][list(ids)],
            data["positive"],
            pad([data["drafts"][i] for i in ids]),
            pad([data["drafts"][j] for j in alternate]),
            wrong,
        )
