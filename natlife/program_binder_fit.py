"""Train on a strictly developmental split. Never construct a challenge suite."""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from time import monotonic

import torch

from .continual import digest
from .induction_eval import commit
from .order_course import corpus
from .order_program import lower
from .program_actions import Invalid
from .program_actions_run import hashed, snapshot
from .program_binder import Binder, context_ids, pad, trace, vector, vocabulary
from .typed_actions_course import development

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "adapters"
RESULTS = ROOT / "results"
SEED = 791593
UPSTREAM = (
    "program_actions.py", "program_actions_run.py", "typed_actions_course.py",
    "order_concepts.py", "order_reader.py", "order_program.py", "order_course.py",
    "typed_actions_model.py", "program_binder.py", "program_binder_fit.py",
)


def path(tag, extension, folder=STORE):
    if not re.fullmatch("[a-z][a-z0-9_]{0,39}", tag):
        raise ValueError("expected a short local run label")
    return folder / f"program_binder_{tag}{extension}"


def save_new(payload, target):
    pending = target.with_suffix(".pending")
    if target.exists():
        raise FileExistsError(target)
    with pending.open("xb") as stream:
        torch.save(payload, stream)
    pending.rename(target)


def metadata():
    return {name: digest(ROOT / name) for name in UPSTREAM}


def teaching():
    _, historical, verified = snapshot()
    fitting, dev = development(historical)
    ordered, withheld = corpus()
    convert = lru_cache(None)(lower)
    ordered_rows = [(q, convert(p), "ordered") for q, p in ordered]
    train = [*fitting, *ordered_rows]
    info = dict(
        historical_split=verified["training"],
        original_manifest=verified["historical_and_courses"],
        historical_training=hashed(fitting),
        pilot=hashed(dev),
        ordered_training=hashed(ordered_rows),
        rows=len(train),
        programs=len({s for _, s, _ in train}),
        training=hashed(train),
        sources=metadata(),
    )
    return train, info, (historical, dev, ordered_rows, withheld)


def disagreements(sequences):
    """Mark every decision with two possible continuations of an identical prefix.

    Partition recursively by the next action. Mark all descendants of a fork
    at its divergence index, then continue with the separate subtrees.
    """
    marks = [[1] * len(y) for y in sequences]
    pending = [(list(range(len(sequences))), 0)]
    while pending:
        group, pos = pending.pop()
        if len(group) < 2:
            continue
        parts = defaultdict(list)
        for i in group:
            if pos < len(sequences[i]):
                parts[sequences[i][pos]].append(i)
        if len(parts) > 1:
            for subset in parts.values():
                for i in subset:
                    marks[i][pos] = 7
        pending.extend((subset, pos + 1) for subset in parts.values() if len(subset) > 1)
    return marks


def prepare(train, info):
    groups = defaultdict(list)
    for text, src, _ in train:
        groups[src].append(text)
    words = vocabulary(q for q, _, _ in train)
    fields = {}
    actions = {}
    choices = defaultdict(set)
    skipped = Counter()
    rows = []
    prompts = defaultdict(list)
    edge_freq = Counter()
    canonical_codes = set()
    for source, variants in groups.items():
        try:
            canonical, events, states = trace(source)
        except Invalid as exc:
            skipped[str(exc).split(" ", 1)[0]] += 1
            continue
        prompts[canonical].extend(variants)
        if canonical in canonical_codes:
            continue
        canonical_codes.add(canonical)
        decisions, targets = [], []
        last = 1
        for (slot, tag, action), state in zip(events, states, strict=True):
            fields.setdefault((slot, tag), len(fields) + 1)
            target = actions.setdefault(action, len(actions) + 2)
            choices[slot].add(target)
            decisions.append(context_ids(state, last, fields, actions))
            targets.append(target)
            last = target
        edges = {(state[1], state[0], y) for state, y in zip(decisions, targets, strict=True)}
        edge_freq.update(sorted(edges))
        rows.append((canonical, torch.tensor(decisions, dtype=torch.int32), targets, edges))
    marks = disagreements([x[2] for x in rows])
    features = {a: i for i, (a, n) in enumerate(edge_freq.most_common(1536)) if n >= 3}
    labels = torch.zeros((len(rows), len(features)))
    samples = []
    for i, (src, states, targets, edges) in enumerate(rows):
        labels[i, [features[a] for a in edges if a in features]] = 1
        texts = [vector(q, words) for q in prompts[src]]
        samples.append((texts, states, torch.tensor(targets), torch.tensor(marks[i]), i))
    feature_weight = ((len(rows) - labels.sum(0)) / labels.sum(0)).sqrt().clamp(1, 12)
    spec = dict(
        vocab=words, tags=fields, symbols=[(), (), *actions],
        edges=len(features), options={slot: sorted(values) for slot, values in choices.items()},
    )
    stats = dict(
        skipped=dict(skipped), programs=len(samples),
        inputs=sum(len(row[0]) for row in samples),
        positions=sum(len(row[2]) for row in samples),
        divergences=sum(sum(x > 1 for x in seq) for seq in marks),
        actions=len(actions), fields=len(fields), words=len(words), edges=len(features),
    )
    return dict(spec=spec, stats=stats, manifest=info, rows=samples, labels=labels, edge_weights=feature_weight)


def stream(data, rng, batch, epoch, total):
    rows = sorted(data["rows"], key=lambda r: len(r[2]) + rng.randrange(28))
    chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    rng.shuffle(chunks)
    for chunk in chunks:
        forms, states, targets, marks, ids = zip(*chunk, strict=True)
        choices = [rng.sample(t, 2) if len(t) >= 2 else [t[0], t[0]] for t in forms]
        views = pad([r[0] for r in choices] + [r[1] for r in choices])
        x = pad(states)
        mask = (torch.rand(x[:, :, 0].shape) < (0.04 if epoch < total * 0.75 else 0.008)) & (x[:, :, 0] > 1)
        x[:, :, 0].masked_fill_(mask, 0)
        primary, paired = views.chunk(2)
        yield primary, paired, x, pad(targets), pad(marks), data["labels"][list(ids)], data["edge_weights"]


def peak_mb():
    try:
        import psutil
    except ImportError:
        return None
    usage = psutil.Process().memory_info()
    return round(getattr(usage, "peak_wset", usage.rss) / (1024 * 1024), 1)


def get_data():
    cache = path("course", ".pt")
    if cache.exists():
        data = torch.load(cache, weights_only=True, map_location="cpu")
        if data["manifest"]["sources"] != metadata():
            raise ValueError("training cache source mismatch")
    else:
        inputs, info, _ = teaching()
        print("verified teaching", info["rows"], info["programs"], flush=True)
        data = prepare(inputs, info)
        save_new(data, cache)
    print("prepared", data["stats"], "peak MB", peak_mb(), flush=True)
    return data, digest(cache)


def fit(tag, epochs, batch, seed, threads):
    destination = path(tag, ".pt")
    report = path(tag + "_training", ".json", RESULTS)
    history_file = path(tag + "_epochs", ".json")
    if any(p.exists() for p in (destination, report, history_file)):
        raise FileExistsError("run label already exists")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    data, cache = get_data()
    spec = data["spec"]
    model = Binder(len(spec["vocab"]) + 2, len(spec["tags"]) + 1, spec["symbols"], spec["edges"])
    count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.005, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00024)
    history = []
    print("parameters", count, "setup seconds", round(monotonic() - start, 1), flush=True)
    for epoch in range(1, epochs + 1):
        scores = torch.zeros(4, dtype=torch.long)
        t0 = monotonic()
        cost = 0
        steps = 0
        for args in stream(data, rng, batch, epoch, epochs):
            opt.zero_grad(set_to_none=True)
            loss, hits = model.loss(*args)
            loss.backward()
            if not history and not steps:
                missing = [name for name, p in model.named_parameters() if p.grad is None]
                if missing:
                    raise ValueError(f"unconnected parameters: {missing}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scores += hits
            cost += float(loss.detach())
            steps += 1
        schedule.step()
        hit, total, d_hit, d_total = scores.tolist()
        history.append(dict(
            epoch=epoch, correct=hit, positions=total, divergence_correct=d_hit, divergences=d_total,
            accuracy=round(hit / total, 6), branch_accuracy=round(d_hit / d_total, 6),
            loss=round(cost / steps, 6), seconds=round(monotonic() - t0, 2),
            elapsed=round(monotonic() - start, 2), peak_mb=peak_mb(),
        ))
        commit(history_file, history)
        print(history[-1], flush=True)
    summary = dict(
        scope="Training only, excluding the historical pilot groups and held ordered combinations.",
        tag=tag, seed=seed, epochs=epochs, batch=batch, cpu_threads=threads,
        torch=str(torch.__version__), data_digest=cache, manifest=data["manifest"], training=data["stats"],
        parameters=count, gradient_connected=count, steps=history, peak_mb=peak_mb(),
    )
    if data["manifest"]["sources"] != metadata():
        raise ValueError("source changed during training")
    save_new(dict(**spec, weights=model.state_dict(), report=summary), destination)
    commit(report, dict(**summary, sha256=digest(destination)))
    print("trained", report.name, digest(destination), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--epochs", type=int, default=52)
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--threads", type=int, default=2, choices=(1, 2, 3))
    fit(**vars(parser.parse_args()))

