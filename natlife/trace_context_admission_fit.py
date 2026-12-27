"""Current-turn admission and old/new operand binding with isolated supervision."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .occasion_verify_fit import signature
from .occasion_verify_model import LIMIT, encode
from .trace_context_audit import ROOT, save
from .neural_dialogue import restore
from .trace_context_admission import ACTS, NAME, PARENT, SCHEMA, Admission
from .trace_context_admission_cases import WORLDS, statements, changes, sessions
from .trace_context_admission_lessons import sample
from .trace_context_revision_eval import fresh
from .trace_context_revision_fit import FILES as EDIT_FILES, excluded as edit_excluded
from .trace_context_shared import SharedReader
from .trace_context_shared_fit import FILES as SHARED_FILES, exclusions as shared_exclusions

FILES = tuple(sorted({
    *EDIT_FILES, *SHARED_FILES,
    "trace_context_admission", "trace_context_admission_fit", "trace_context_admission_cases",
    "trace_context_admission_lessons", "trace_context_revision_eval",
    "trace_context_repair_eval", "trace_context_repair_cases",
}))


def materials():
    return {
        "modules": {k: digest(ROOT / (k + ".py")) for k in FILES},
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
    }


def exclusions():
    # Build a ban list only. No answer, action or span labels from evaluation
    # are consulted by the random source or objective.
    names, reserved = shared_exclusions()
    reserved.update(edit_excluded())
    entities = set(names)
    for world in WORLDS:
        entities.update(world)
    for item in (*fresh(), *changes()):
        reserved.add(signature(item.line))
        entities.add(item.prior)
        if item.answer:
            entities.add(item.answer)
    reserved.update(signature(x.line) for x in statements())
    for _, lines in sessions():
        reserved.update(signature(x.text) for x in lines)
    return tuple(sorted(entities)), reserved


def inherited(reserved):
    path = ROOT / "results" / ("train_" + PARENT + ".json")
    manifest = json.loads(path.read_text(encoding="utf8"))
    if digest(ROOT / "adapters" / (PARENT + ".pt")) != manifest["sha256"]:
        raise ValueError("changed parent checkpoint")
    raw = restore(PARENT)["hashes"].numpy()
    if sha256(raw).hexdigest() != manifest["ledger"]:
        raise ValueError("changed parent membership")
    ledger = {row.tobytes() for row in raw}
    if ledger & reserved:
        raise ValueError("held-out material was seen in parent training")
    return ledger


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
        counters[ACTS[target[0]]] += 1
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
        write = y[:, 0].ge(3)
        edits = y[:, 0].eq(4)
        requests = y[:, 0].eq(1) | y[:, 0].eq(2)
        stats.update(
            n=len(y),
            exact=int(exact.sum()),
            writes=int(write.sum()),
            exact_writes=int((write & exact).sum()),
            false_write=int((~write & predicted[:, 0].ge(3)).sum()),
            edits=int(edits.sum()),
            exact_edits=int((edits & exact).sum()),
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
    initial = inherited(held)
    validation, seen = set(), set()
    h = sha256()
    d = sha256()
    devcounts = Counter()
    dev = [batch(rng, 64, validation, held | validation | initial, words, d, devcounts) for _ in range(24)]
    excluded = held | validation
    counts = Counter()
    model = Admission(SharedReader.load(PARENT)).train()
    extra = [param for layer in (model.frame, model.tag, model.relative, model.global_mix)
             for param in layer.parameters()]
    old = [p for p in model.parameters() if all(p is not q for q in extra)]
    opt = torch.optim.AdamW(
        [{"params": old, "lr": 0.00056}, {"params": extra, "lr": 0.00135}],
        weight_decay=0.007,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    start = monotonic()
    snapshots = []
    for i in range(1, steps + 1):
        x, y, spans = batch(rng, width, seen, excluded, words, h, counts)
        noise = torch.rand(x.shape) < torch.where(spans.gt(0), 0.185, 0.003)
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
        "parent_unique": len(initial),
        "parent_collision": len(initial & held),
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
            "Fresh synthetic current-turn observation, quotation, uncertainty, question, habit and "
            "correction training. Old and replacement referents have different per-character tags. "
            "Excludes exact reserved lines and selected entity substrings from all current draws. "
            "Inherits a prior encoder with different entity restrictions. Validation uses the same "
            "generators, independent utterances, and no development overlap with the parent ledger."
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
    p.add_argument("--steps", default=4200, type=int)
    p.add_argument("--width", default=64, type=int)
    p.add_argument("--seed", default=44253883, type=int)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(p.parse_args()))
