"""Learn length-independent multi-hop evidence under matched deletion controls."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .paragraph import WIDTH, BlockReader
from .paragraph_train import example, pack, teacher_sources
from .synthetic_long import build
from .timeline import batch_text


def fillers(r):
    for k in range(10):
        yield from build(k * 5 + 3, r.randrange(10**9), include_noise=True)["noise"]


def loss(model, rows, noise, extra):
    ids, q, labels, bits, target, a, z = pack(rows)
    b, n, w = ids.shape
    key, features = model.encode(ids.flatten(0, 1))
    q, _ = model.encode(q)
    key = key.view(b, n, -1)
    features = features.view(b, n, w, -1)
    if extra:
        # One shared pool is encoded once, each row draws an independent
        # sequence. Random positions preserve order among source spans.
        filler, _ = model.encode(batch_text(noise)[0])
        injected = filler[torch.randint(len(noise), (b, extra))]
        places = torch.rand(b, n + extra).argsort(1)[:, :n].sort(1).values
        order = torch.ones(b, n + extra, dtype=torch.bool)
        order.scatter_(1, places, False)
        packed = key.new_empty(b, n + extra, key.size(-1))
        packed[order] = injected.flatten(0, 1)
        packed[~order] = key.flatten(0, 1)
        bits = torch.zeros(b, n + extra).scatter(1, places, bits)
    else:
        places = torch.arange(n)[None].expand(b, n)
        packed = key
    exists = labels[:, 0].bool()
    ix = torch.arange(b)[exists]
    source = target[exists]
    pos = places[ix, source]
    decision, weights, joint = model.locate(packed, q, torch.ones_like(bits, dtype=torch.bool))
    prediction = model.extract(ids[ix, source], features[ix, source], joint[ix, pos])
    gate = F.binary_cross_entropy_with_logits(decision, labels)
    # Hardest distractors plus the complete set of true supporting edges.
    score = weights[:, :, 1]
    negative = F.softplus(score.masked_fill(bits.bool(), -1e4)).topk(min(4, score.size(1)), dim=1).values
    path = F.softplus(-score[bits.bool()]).mean() + negative.mean()
    pointer = F.cross_entropy(weights[exists, :, 0], pos)
    span = F.cross_entropy(prediction[:, :, 0], a[exists]) + F.cross_entropy(
        prediction[:, :, 1], z[exists]
    )
    match = (
        (weights[exists, :, 0].argmax(1) == pos)
        & (prediction[:, :, 0].argmax(1) == a[exists])
        & (prediction[:, :, 1].argmax(1) == z[exists])
    )
    accurate = (decision[:, 0] > 0) == exists
    support = ((score > 0) == bits.bool()).all(1)
    return 2 * gate + 0.5 * path + 0.75 * pointer + 0.55 * span, torch.stack(
        (match.float().mean(), accurate.float().mean(), support.float().mean())
    ).detach()


def train(name="n1_range", parent="n1_paragraph_early", steps=4800, seed=399522, rate=0.00058):
    r = random.Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    model = BlockReader.load(parent).train()
    optim = torch.optim.AdamW(model.parameters(), lr=rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=rate * 0.15)
    stats = dict(
        source=digest(Path(__file__)),
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        reader=digest(ROOT / "paragraph.py"),
        training=digest(ROOT / "paragraph_train.py"),
        seed=seed,
        steps=steps,
        rate=rate,
        log=[],
    )
    pool = list(fillers(r))
    sources = teacher_sources()
    stats["verified_scenes"] = sources
    t = time.monotonic()
    window = []
    for i in range(1, steps + 1):
        extra = r.choice([0, 0, 0, 2, 8, 15, 30, 60, 100, 200, 450, 900, 1200])
        n = r.randrange(6, 12)
        rows = [example(r, sources, n, pool) for _ in range(10)]
        while not any(x[5] for x in rows):
            rows[0] = example(r, sources, n, pool)
        error, stat = loss(model, rows, r.sample(pool, 48), extra)
        optim.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        sched.step()
        window.append(stat)
        if i == 1 or i % 200 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - t, 1),
                loss=round(error.item(), 5),
                span_present_sources=[round(v, 4) for v in torch.stack(window).mean(0).tolist()],
            )
            stats["log"].append(row)
            print(row, flush=True)
            window = []
        if i in (1600, steps):
            f = ROOT / "adapters" / (name + ("_early" if i != steps else "") + ".pt")
            temp = f.with_suffix(".part")
            torch.save(dict(width=WIDTH, model=model.state_dict()), temp)
            temp.replace(f)
    stats["weight"] = digest(f)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )
    from .paragraph_audit import audit

    audit(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--name", default="n1_range")
    p.add_argument("--parent", default="n1_paragraph_early")
    train(**vars(p.parse_args()))
