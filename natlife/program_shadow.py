"""Mine real drafts on disjoint families of the existing training split, without running them.

Every fold starts with an empty vocabulary and freshly initialized weights.
The outputs are additional training signals only, never a measure of success
on the independent executable regression. No test question is a model input.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from random import Random

import torch

from .continual import digest
from .program_actions import Invalid
from .program_actions_run import hashed
from .program_binder import trace
from .program_binder_fit import RESULTS, ROOT, save_new
from .program_reason import ReasonWriter
from .program_reason_data import compile_course
from .program_reason_fit import initialize, optimize, path
from .program_rephrase_course import training
from .program_rephrase_fit import sources as inherited

FOLDS = 3
SEED = 251309
COPIES = 14


def sources():
    return {**inherited(), "program_shadow.py": digest(ROOT / "program_shadow.py")}


def partitions(train, folds=FOLDS):
    """Join aliases, shared prompts and families before balancing fold sizes."""
    if folds < 2:
        raise ValueError("at least two folds")
    parents = {}

    def root(x):
        parents.setdefault(x, x)
        while x != parents[x]:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def join(a, b):
        x, y = root(a), root(b)
        if x != y:
            parents[y] = x

    codes = {}
    first = {}
    queries = {}
    for text, src, family in train:
        if src not in codes:
            try:
                codes[src] = trace(src)[0]
            except Invalid:
                codes[src] = None
        canonical = codes[src]
        if canonical is None:
            continue
        join(family, first.setdefault(canonical, family))
        join(family, queries.setdefault(text, family))
    families = defaultdict(list)
    for code, fam in first.items():
        families[root(fam)].append(code)
    if len(families) < folds:
        raise ValueError("too few separate groups")
    where = {}
    counts = [0] * folds
    for key, parts in sorted(families.items(), key=lambda p: (-len(p[1]), hashed(p[0]))):
        index = min(range(folds), key=counts.__getitem__)
        counts[index] += len(parts)
        where[key] = index
    grouped = [[] for _ in counts]
    for text, src, fam in train:
        if codes[src] is not None:
            grouped[where[root(fam)]].append((text, src, fam))
    return grouped, codes


def split(groups, codes, fold):
    fit = [row for i, g in enumerate(groups) if i != fold for row in g]
    held = groups[fold]
    for key in (lambda x: x[0], lambda x: codes[x[1]], lambda x: x[2]):
        if not set(map(key, fit)).isdisjoint(map(key, held)):
            raise ValueError("inner split leaked")
    choices = {}
    # Include late paraphrases without adapting selection to any predicted answer.
    for q, s, _ in held:
        choices[codes[s]] = q
    return fit, choices


def record(target, data):
    if target.exists():
        raise FileExistsError(target)
    temp = target.with_suffix(".tmp")
    with temp.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temp.rename(target)


def locations(tag, i):
    return (
        path(tag, f"_fold{i}.pt"),
        path(tag, f"_fold{i}_outputs.json"),
        path(tag, f"_fold{i}_audit.json", RESULTS),
    )


def prepare(tag, i, meta, fit, queries, epochs, seed):
    return dict(
        tag=tag,
        fold=i,
        total=FOLDS,
        seed=seed + i,
        epochs=epochs,
        training=meta["training"],
        fit=hashed(fit),
        fit_rows=len(fit),
        held=hashed(list(queries.items())),
        held_programs=len(queries),
        sources=sources(),
        scope="Training-only shadow drafts. No transfer, evaluation prompts, test outcomes, or execution.",
    )


def load_info(meta, model):
    pkg = torch.load(model, weights_only=True, map_location="cpu")
    if pkg["meta"] != meta:
        raise ValueError("different fold configuration")
    return pkg


def train_fold(meta, model, fit):
    torch.manual_seed(meta["seed"])
    data = compile_course(fit, {"pilot": True})
    net, widths, parent = initialize(data, True)
    if parent is not None or widths:
        raise ValueError("contaminated initialization")
    print(
        "fold",
        meta["fold"],
        "from scratch",
        data["stats"]["programs"],
        meta["held_programs"],
        flush=True,
    )
    history = []
    for stats in optimize(net, data, Random(meta["seed"]), meta["epochs"], 16, True):
        history.append(stats)
        print(
            meta["fold"],
            stats["epoch"],
            stats["loss"],
            stats["draft_forks"],
            stats["seconds"],
            flush=True,
        )
    if sources() != meta["sources"]:
        raise ValueError("training source changed")
    save_new(
        dict(**data["spec"], weights=net.state_dict(), meta=meta, history=history, stats=data["stats"]),
        model,
    )


def generate(package, queries):
    writer = ReasonWriter(package, [], package["stats"]["semantic_count"])
    pairs = list(queries.items())
    for offset in range(0, len(pairs), 32):
        batch = pairs[offset : offset + 32]
        outputs = writer.generate([q for _, q in batch], mode="draft")
        for (code, q), res in zip(batch, outputs, strict=True):
            yield dict(target=hashed(code), question=hashed(q), answer=res["answer"])
        if offset % 256 == 0:
            print("drafts", offset + len(batch), "/", len(pairs), flush=True)


def inspect(rows, queries):
    stats = Counter()
    for row, (code, q) in zip(rows, queries.items(), strict=True):
        if row["target"] != hashed(code) or row["question"] != hashed(q):
            raise ValueError("draft assignment drift")
        if not row["answer"]:
            stats["empty"] += 1
            continue
        try:
            other = trace(row["answer"])[0]
        except (Invalid, ValueError, SyntaxError, RecursionError, OverflowError):
            stats["invalid"] += 1
        else:
            stats["identical" if other == code else "different"] += 1
    return dict(stats)


def run(tag, epochs, seed, replay):
    if epochs < 1:
        raise ValueError("positive epochs required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info = training(SEED, COPIES)
    groups, codes = partitions(train)
    for i in range(FOLDS):
        model, outputs, audit = locations(tag, i)
        fit, queries = split(groups, codes, i)
        meta = prepare(tag, i, info, fit, queries, epochs, seed)
        if not model.exists():
            if replay or outputs.exists() or audit.exists():
                raise ValueError("missing model")
            train_fold(meta, model, fit)
        package = load_info(meta, model)
        if outputs.exists():
            rows = json.loads(outputs.read_text("utf8"))
            if replay and rows != list(generate(package, queries)):
                raise ValueError("replay differed")
        else:
            if replay or audit.exists():
                raise ValueError("missing drafts")
            rows = list(generate(package, queries))
            record(outputs, rows)
        summary = dict(
            **meta,
            model=digest(model),
            drafts=digest(outputs),
            counts=inspect(rows, queries),
            steps=package["history"],
            labels=package["stats"],
        )
        if audit.exists():
            if json.loads(audit.read_text("utf8")) != summary:
                raise ValueError("summary drift")
        elif replay:
            raise ValueError("missing summary")
        else:
            record(audit, summary)
        print("checked", audit.name, summary["counts"], flush=True)
        del package, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--seed", type=int, default=71042)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
