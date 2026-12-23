"""Tune social attention with earlier tasks interleaved. No evaluation imports."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .affective_delta import BASE, NAME, REQUEST, DeltaReader
from .affective_memory import LABELS
from .affective_turns import lesson
from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text


def sample(r, n):
    lines = []
    targets = []
    while len(lines) < n:
        q, a, b, m, intent, ref = lesson(r)
        if not q or len(q) > 94:
            continue
        start = q.index(ref) + 1 if ref else 0
        end = start + len(ref) - 1 if ref else 0
        row = [l.index(x) for x, l in zip((a, b, m, intent), (*LABELS, REQUEST), strict=True)]
        lines.append(q)
        targets.append(row + [start, end])
    return lines, torch.tensor(targets).T


def fit(name=NAME, steps=3600, seed=625711, batch=36):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    model = DeltaReader.trainable().train()
    tags = Counter()
    ledger = set()
    groups = {"new": [], "old": [], "embedding": []}
    for key, p in model.named_parameters():
        if not p.requires_grad:
            continue
        group = (
            "embedding"
            if key.startswith("tok.")
            else "new"
            if key.startswith(("bounds.", "relation."))
            else "old"
        )
        groups[group].append(p)
    opt = torch.optim.AdamW(
        [
            dict(params=groups[k], lr=rate)
            for k, rate in dict(new=0.003, old=0.00071, embedding=0.00064).items()
        ],
        weight_decay=0.004,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00010)
    log = []
    total = correct = 0
    for i in range(1, steps + 1):
        lines, y = sample(r, batch)
        tags.update(REQUEST[j] for j in y[3].tolist())
        ledger.update(sha256(q.encode()).digest() for q in lines)
        output = model.features(batch_text(lines)[0])
        losses = [F.cross_entropy(v, t) for v, t in zip(output, y, strict=True)]
        loss = sum(w * l for w, l in zip((1, 1, 0.75, 1.5, 0.55, 0.55), losses, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        total += batch
        correct += int((torch.stack([v.argmax(1) for v in output]) == y).all(0).sum())
        if i == 1 or i % 200 == 0 or i == steps:
            log.append(dict(step=i, loss=round(loss.item(), 5), correct=correct, n=total))
            print(log[-1], flush=True)
            total = correct = 0
    meta = dict(
        name=name,
        parent=BASE,
        seed=seed,
        steps=steps,
        batch=batch,
        labels=REQUEST,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        parent_sha256=digest(ROOT / "adapters" / (BASE + ".pt")),
        lesson_hash=sha256(b"".join(sorted(ledger))).hexdigest(),
        distinct=len(ledger),
        counts=dict(tags),
        sources={
            f: digest(ROOT / (f + ".py"))
            for f in (
                "affective_turns",
                "affective_delta",
                "affective_delta_fit",
                "affective_memory",
                "affective_extend",
                "affective_data",
            )
        },
        log=log,
    )
    with path.open("xb") as f:
        torch.save(dict(model=model.state_dict(), meta=meta), f)
    report.write_text(
        json.dumps(dict(meta, sha256=digest(path)), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print("done", digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=NAME)
    p.add_argument("--steps", type=int, default=3600)
    p.add_argument("--seed", type=int, default=625711)
    fit(**vars(p.parse_args()))
