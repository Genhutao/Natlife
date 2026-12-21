"""Negative and cross-relation corrections for the first associative cursor."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .growth_graph import Cursor, Q, R, signals
from .growth_language import EDGES, QUESTIONS
from .growth_train import batch


def alternatives(rng, b, n):
    # All query-relation pairings, including unsupported requests. Cases may have multiple revisions.
    s = torch.randint(10, 30, (b, n))
    v = torch.randint(10, 30, (b, n))
    rel = torch.randint(R, (b, n))
    important = torch.rand(b, n).round()
    days = torch.zeros(b, n)
    valid = torch.ones_like(s, dtype=torch.bool)
    qs = torch.randint(Q, (b,))
    target = torch.full((b, 4), -100)
    for j in range(b):
        q = int(qs[j])
        pool = rng.sample(range(n), n)
        order = sorted(rng.sample(range(n), rng.randint(1, 4)))
        types = [rng.randint(0, 2) for _ in order]
        for i, k in zip(order, types, strict=True):
            s[j, i], rel[j, i] = 0, k
            pool.remove(i)
        current = order[0 if q == 1 else -1]
        at = {}
        for kind in rng.sample([3, 4, 5], rng.randrange(4)):
            i = pool.pop()
            s[j, i], rel[j, i] = 0, kind
            at[kind] = i
        gold = ()
        if q in (0, 1, 2, 6):
            relation = int(rel[j, current])
            if relation == (1, 1, 2, 0)[(0, 1, 2, 6).index(q)]:
                gold = (2 * current + 1,)
            elif q in (0, 1) or (q == 2 and relation == 0):
                gold = (2 * current, n * 2)
                v[j, current] = 1
        elif q in at:
            gold = (2 * at[q] + 1,)
        elif q in (4, 5) and 3 in at:
            v[j, at[3]] = 1
            gold = (2 * at[3], n * 2)
        if not gold:
            gold = (n * 2,)
        target[j, : len(gold)] = torch.tensor(gold)
    return signals(s, v, rel, qs, torch.zeros(b, dtype=torch.long), days, important, valid), target


def train():
    seed = 87668
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = Random(seed)
    net = Cursor()
    steps = 13800
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00017)
    pairs = torch.cartesian_prod(torch.arange(Q), torch.arange(R), torch.arange(R))
    p, r, s = pairs.T
    lessons = torch.cat([F.one_hot(a, n) for a, n in ((p, Q), (r, R), (s, R))], -1).float()
    overlap = ((r == s) | ((r < 3) & (s < 3))).float()
    start = time.monotonic()
    stats = dict(
        source=digest(ROOT / "growth_conflicts.py"),
        parent_data=digest(ROOT / "growth_train.py"),
        seed=seed,
        steps=steps,
        batch=64,
        log=[],
    )
    for i in range(1, steps + 1):
        extra = rng.random() < 0.36
        x, y = (alternatives if extra else batch)(rng, 64, rng.choice((10, 14, 21)))
        out = net(x, steps=y.size(1))
        match = net.competition(lessons)[:, 0]
        loss = F.cross_entropy(
            out.flatten(0, 1), y.flatten()
        ) + 0.45 * F.binary_cross_entropy_with_logits(match, overlap)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.7, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 300 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                contrast=extra,
                loss=round(float(loss.detach()), 6),
                paths=int(((out.argmax(-1) == y) | (y == -100)).all(1).sum()),
            )
            print(row, flush=True)
            stats["log"].append(row)
    path = ROOT / "adapters/n1_conflicts.pt"
    torch.save(dict(model=net.state_dict(), vocabulary=EDGES + QUESTIONS), path)
    stats["sha256"] = digest(path)
    (ROOT / "results/train_n1_conflicts.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
