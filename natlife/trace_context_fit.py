"""Train a scope-and-argument head without episodic answers or profile access."""

import argparse
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .occasion_verify_fit import signature
from .occasion_verify_model import LIMIT, Verifier, encode
from .trace_context_audit import ROOT, freeze, save, utterances
from .trace_context_lessons import sample
from .trace_context_reader import ACTS, NAME, PARENT, SCHEMA, ContextReader

FILES = (
    "trace_context_fit",
    "trace_context_reader",
    "trace_context_lessons",
    "trace_context_cases",
    "trace_context_audit",
    "occasion_verify_model",
    "occasion_verify_fit",
    "occasion_verify_lessons",
    "occasion_lessons",
    "occasion_model",
    "spoken_fit",
)


def materials():
    return {
        "modules": {key: digest(ROOT / (key + ".py")) for key in FILES},
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
    }


def excluded():
    reject = set()
    for split in ("dev", "test"):
        freeze(split)
        for examples in utterances(split).values():
            reject.update(signature(s) for s in examples)
    return reject


def batch(rng, width, seen, reserved, history):
    data = []
    while len(data) < width:
        text, targets, tags = sample(rng)
        if not 1 <= len(text) <= LIMIT:
            continue
        key = signature(text)
        if key in reserved:
            continue
        seen.add(key)
        history.update(key + bytes(targets) + bytes(tags))
        data.append((text, targets, tags))
    rows, labels, tags = zip(*data, strict=True)
    ids = encode(rows)
    spans = torch.tensor(
        [[-100, *line, *([-100] * (ids.size(1) - len(line) - 1))] for line in tags]
    )
    return ids, torch.tensor(labels), spans


@torch.inference_mode()
def assess(net, dev):
    score = Counter()
    net.eval()
    for x, labels, masks in dev:
        *logits, tags = net(x)
        predicted = torch.stack([v.argmax(-1) for v in logits], -1)
        right = labels == predicted
        exact = right.all(1) & ((tags.argmax(-1) == masks) | (masks == -100)).all(1)
        neg, recurring = labels[:, 0].eq(0), labels[:, 0].eq(2)
        score.update(
            n=len(x),
            correct=int(exact.sum()),
            scope=int(right[:, 0].sum()),
            unrelated=int(neg.sum()),
            unrelated_trigger=int((neg & predicted[:, 0].ne(0)).sum()),
            habits=int(recurring.sum()),
            exact_habits=int((recurring & exact).sum()),
            single_as_habit=int((labels[:, 0].eq(1) & predicted[:, 0].eq(2)).sum()),
        )
    net.train()
    return score


def train(tag, steps, width, seed):
    if not tag.isalnum() or steps < 2 or width < 4:
        raise ValueError("invalid run")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    record = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or record.exists():
        raise FileExistsError(name)
    torch.manual_seed(seed)
    rng = Random(seed)
    sources = materials()
    reserved = excluded()
    seen, validation = set(), set()
    h = sha256()
    dv = sha256()
    dev = [batch(rng, 64, validation, reserved | validation, dv) for _ in range(24)]
    holdout = reserved | validation
    model = ContextReader(Verifier.load(PARENT)).train()
    heads = list(model.frame.parameters()) + list(model.tag.parameters())
    old = [p for p in model.parameters() if all(p is not q for q in heads)]
    opt = torch.optim.AdamW(
        [{"params": old, "lr": 0.00065}, {"params": heads, "lr": 0.0023}],
        weight_decay=0.007,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    counts = Counter()
    snapshots = []
    start = monotonic()
    for i in range(1, steps + 1):
        x, y, spans = batch(rng, width, seen, holdout, h)
        counts.update(ACTS[k] for k in y[:, 0].tolist())
        corruption = torch.rand(x.shape) < torch.where(spans.gt(0), 0.095, 0.004)
        *outputs, tags = model(x.masked_fill(corruption & x.gt(3), 3))
        primary = sum(
            a * F.cross_entropy(z, y[:, j])
            for j, (a, z) in enumerate(zip((2.5, 1.2, 1.0, 1.0, 1.0, 1.0), outputs, strict=True))
        )
        loss = primary + 4.0 * F.cross_entropy(tags.transpose(1, 2), spans)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 300 == 0 or i == steps:
            row = {
                "step": i,
                "seconds": round(monotonic() - start, 2),
                "loss": round(float(loss.detach()), 6),
                **assess(model, dev),
            }
            snapshots.append(row)
            print(row, flush=True)
    if sources != materials() or seen & (reserved | validation):
        raise ValueError("training materials changed or exclusion violated")
    ledger = bytearray(b"".join(sorted(seen)))
    stats = {
        "tag": tag,
        "seed": seed,
        "steps": steps,
        "width": width,
        "counts": counts,
        "sources": sources,
        "parent": PARENT,
        "parameters": sum(p.numel() for p in model.parameters()),
        "unique": len(seen),
        "training_sha256": h.hexdigest(),
        "validation_sha256": dv.hexdigest(),
        "validation_unique": len(validation),
        "excluded": len(reserved),
        "collision": len(seen & reserved),
        "ledger": sha256(ledger).hexdigest(),
        "history": snapshots,
        "scope": "One sentence only. Synthetic supervision for distinguishing a repeated habit, a dated question and another task. No episode, answer, user profile or conversational teacher. The same-generator development group has different surfaces only.",
    }
    with path.open("xb") as handle:
        torch.save(
            {
                "model": model.state_dict(),
                "schema": SCHEMA,
                "meta": stats,
                "hashes": torch.frombuffer(ledger, dtype=torch.uint8).view(-1, 32),
            },
            handle,
        )
    save(record, {**stats, "sha256": digest(path), "checkpoint": path.name})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--width", type=int, default=72)
    p.add_argument("--seed", type=int, default=2717997)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(p.parse_args()))
