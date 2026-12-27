"""Train simultaneous action, argument, short-focus and span representations."""

import argparse
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .occasion_verify_fit import signature
from .occasion_verify_model import LIMIT, encode
from .trace_context_audit import ROOT, freeze, save, utterances
from .trace_context_cases import WORLDS
from .trace_context_open import stories
from .trace_context_reader import ContextReader
from .trace_context_regression import suite as old
from .trace_context_shared import ACTIONS, NAME, PARENT, SCHEMA, SharedReader
from .trace_context_shared_cases import WORDS, suite
from .trace_context_shared_lessons import sample

FILES = (
    "trace_context_shared",
    "trace_context_shared_fit",
    "trace_context_shared_lessons",
    "trace_context_shared_cases",
    "trace_context_reader",
    "trace_context_open",
    "trace_context_audit",
    "trace_context_cases",
    "trace_context_regression",
    "trace_context_lessons",
    "occasion_lessons",
    "occasion_model",
    "occasion_verify_model",
    "occasion_verify_fit",
    "occasion_verify_lessons",
    "spoken_fit",
    "occasion_holdout",
    "occasion_verify_audit",
    "occasion_verify_transfer_audit",
)


def materials():
    return {
        "modules": {k: digest(ROOT / (k + ".py")) for k in FILES},
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
    }


def exclusions():
    # This module alone sees held-out sentences, exclusively for rejection.
    # Reject even a single held-out entity, regardless of its training role.
    entities = set(WORDS)
    sentences = {x.line for x in suite()}
    for split, groups in WORLDS.items():
        freeze(split)
        for group in groups:
            entities.update(group)
        for rows in utterances(split).values():
            sentences.update(rows)
    for _, session in stories():
        sentences.update(x.text for x in session)
    for _, _, lines, _, _ in old():
        sentences.update(lines)
    return tuple(sorted(entities)), {signature(s) for s in sentences}


def batch(rng, width, seen, excluded, entities, stream, counters):
    rows = []
    while len(rows) < width:
        text, target, spans = sample(rng)
        if not 1 <= len(text) <= LIMIT:
            continue
        key = signature(text)
        if key in excluded:
            counters["blocked_surface"] += 1
            continue
        if any(word in text for word in entities):
            counters["blocked_entity"] += 1
            continue
        seen.add(key)
        counters[ACTIONS[target[0]]] += 1
        stream.update(key + bytes(target) + bytes(spans))
        rows.append((text, target, spans))
    lines, gold, tags = zip(*rows, strict=True)
    x = encode(lines)
    y = torch.tensor(gold)
    mask = torch.tensor([[-100, *t, *([-100] * (x.size(1) - 1 - len(t)))] for t in tags])
    return x, y, mask


@torch.inference_mode()
def assess(model, dev):
    model.eval()
    stats = Counter()
    for x, y, tags in dev:
        *heads, present, spans = model(x)
        predicted = torch.stack([v.argmax(-1) for v in heads], -1)
        correct = (predicted == y[:, :5]).all(1) & (present.gt(0) == y[:, 5:].bool()).all(1)
        exact = correct & ((spans.argmax(-1) == tags) | tags.eq(-100)).all(1)
        write = y[:, 0].eq(3)
        requests = y[:, 0].eq(1) | y[:, 0].eq(2)
        stats.update(
            n=len(y),
            exact=int(exact.sum()),
            writes=int(write.sum()),
            exact_writes=int((write & exact).sum()),
            false_write=int((~write & predicted[:, 0].eq(3)).sum()),
            queries=int(requests.sum()),
            exact_queries=int((requests & exact).sum()),
            wrong_verb=int(predicted[:, 0].ne(y[:, 0]).sum()),
        )
    model.train()
    return stats


def train(tag, steps, width, seed):
    if not tag.isalnum() or steps < 2 or width < 4:
        raise ValueError("bad run")
    name = NAME + "_" + tag
    path = ROOT / "adapters" / (name + ".pt")
    record = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or record.exists():
        raise FileExistsError(name)
    torch.manual_seed(seed)
    rng = Random(seed)
    before = materials()
    words, held = exclusions()
    validation, seen = set(), set()
    h = sha256()
    d = sha256()
    devcounts = Counter()
    dev = [batch(rng, 64, validation, held | validation, words, d, devcounts) for _ in range(24)]
    excluded = held | validation
    counts = Counter()
    model = SharedReader(ContextReader.load(PARENT)).train()
    extra = list(model.frame.parameters()) + list(model.tag.parameters())
    old = [p for p in model.parameters() if all(p is not q for q in extra)]
    opt = torch.optim.AdamW(
        [{"params": old, "lr": 0.00065}, {"params": extra, "lr": 0.0016}],
        weight_decay=0.007,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    start = monotonic()
    snapshots = []
    for i in range(1, steps + 1):
        x, y, spans = batch(rng, width, seen, excluded, words, h, counts)
        noise = torch.rand(x.shape) < torch.where(spans.gt(0), 0.105, 0.003)
        *logits, presence, tags = model(x.masked_fill(noise & x.gt(3), 3))
        goal = sum(
            z * F.cross_entropy(output, y[:, k])
            for k, (z, output) in enumerate(zip((3.0, 1.05, 1.0, 1.0, 1.0), logits, strict=True))
        )
        bound = F.cross_entropy(tags.transpose(1, 2), spans, reduction="none")
        lexical = spans.gt(0)
        # Endpoints need their own weight even on rare or novel operands.
        boundary = lexical & ((spans != spans.roll(1, 1)) | (spans != spans.roll(-1, 1)))
        weight = 1.0 + lexical.float() * 0.4 + boundary.float()
        seq = (bound * weight).sum() / spans.ne(-100).sum()
        loss = (
            goal + 2.25 * F.binary_cross_entropy_with_logits(presence, y[:, 5:].float()) + 3.5 * seq
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 300 == 0 or i == steps:
            row = {
                "step": i,
                "loss": round(float(loss.detach()), 6),
                "seconds": round(monotonic() - start, 2),
                **assess(model, dev),
            }
            snapshots.append(row)
            print(row, flush=True)
    if seen & excluded or before != materials():
        raise ValueError("changed input or held-out overlap")
    ledger = bytearray(b"".join(sorted(seen)))
    stats = {
        "tag": tag,
        "seed": seed,
        "steps": steps,
        "width": width,
        "counts": counts,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sources": before,
        "parent": PARENT,
        "ledger": sha256(ledger).hexdigest(),
        "unique": len(seen),
        "validation_unique": len(validation),
        "excluded": len(held),
        "collision": len(seen & held),
        "excluded_entity_count": len(words),
        "excluded_entities_sha256": sha256("\n".join(words).encode()).hexdigest(),
        "training_sha256": h.hexdigest(),
        "validation_sha256": d.hexdigest(),
        "history": snapshots,
        "scope": (
            "Joint synthetic learning of reports, queries, habits and deferral. All current-run draws "
            "exclude entire frozen utterances and every individual named entity or lexical meal in "
            "the frozen stress worlds and fresh reports, by substring. The previous reader was trained "
            "separately and excludes complete stress sentences but was not subject to the new entity ban. "
            "No raw world is used as supervision. Validation shares the synthetic generator."
        ),
    }
    with path.open("xb") as f:
        torch.save(
            {
                "schema": SCHEMA,
                "model": model.state_dict(),
                "meta": stats,
                "hashes": torch.frombuffer(ledger, dtype=torch.uint8).view(-1, 32),
            },
            f,
        )
    save(record, {**stats, "checkpoint": path.name, "sha256": digest(path)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", default=3600, type=int)
    p.add_argument("--width", default=72, type=int)
    p.add_argument("--seed", default=63993799, type=int)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(p.parse_args()))
