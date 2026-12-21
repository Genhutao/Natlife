"""Train on many unrelated micro-worlds. No names, conversation transcripts or deployment policies."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .growth_graph import Cursor, signals
from .growth_language import EDGES, QUESTIONS


def batch(rng, b, n, steps=4):
    # Every id is local to one world. Avoid teaching any lexical or row-position prior.
    subjects = torch.randint(20, 38, (b, n))
    values = torch.randint(20, 38, (b, n))
    kind = torch.randint(6, (b, n))
    impact = torch.rand(b, n)
    age = torch.randint(0, 14, (b, n)).float()
    valid = torch.rand(b, n) > 0.12
    target = torch.full((b, steps), -100)
    queries = []
    for j in range(b):
        q = rng.choice((0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6))
        queries.append(q)
        length = rng.randint(0, 2)
        # No training chain contains both enclosure and custody on a location question.
        if q in (0, 1):
            edges = ([(2,)] if rng.random() < 0.26 else [(0,)] * length) + [(1,)]
        elif q == 2:
            edges = [(0,)] * length + [(2,)]
        elif q in (4, 5):
            edges = [(3,)] * length + [(q,)]
        else:
            edges = [(3 if q == 3 else 0,)]
        omit = rng.randrange(len(edges)) if rng.random() < 0.35 else -1
        positions = rng.sample(range(n), n)
        path = []
        reach = True
        for k, (r,) in enumerate(edges):
            extras = list(range(3, 6)) if r < 3 else [0, 1, 2, 4 if q == 5 else 5]
            # A different property of this very object or another member of its class.
            if rng.random() < 0.75:
                i = positions.pop()
                subjects[j, i], kind[j, i], valid[j, i] = k, rng.choice(extras), True
            if k == omit:
                reach = False
                continue
            i = positions.pop()
            if rng.random() < 0.43:
                other = positions.pop()
                i, other = sorted((i, other), reverse=q != 1)
                subjects[j, other], kind[j, other], valid[j, other] = (
                    k,
                    r if r >= 3 or rng.random() < 0.45 else rng.randrange(3),
                    True,
                )
                values[j, other] = 13 + k
                age[j, other] = 0
            days = rng.choice((0, 0, 0, 1, 2, 3, 5, 6, 8, 10, 13, 16, 21, 27, 32))
            power = rng.random()
            subjects[j, i], values[j, i], kind[j, i] = k, k + 1, r
            age[j, i], impact[j, i], valid[j, i] = days, power, True
            # Distinctness buys time. A fading revision must not resurrect a superseded belief.
            if days > 4 + 22 * power:
                reach = False
            if reach:
                path.append(2 * i + int(k == len(edges) - 1))
        if not reach:
            path.append(n * 2)
        target[j, : len(path)] = torch.tensor(path)
    return signals(
        subjects,
        values,
        kind,
        torch.tensor(queries),
        torch.zeros(b, dtype=torch.long),
        age,
        impact,
        valid,
    ), target


def train(steps=10000):
    torch.set_num_threads(2)
    seed = 39171
    rng = Random(seed)
    torch.manual_seed(seed)
    net = Cursor()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    report = dict(
        seed=seed,
        steps=steps,
        batch=56,
        parameters=sum(x.numel() for x in net.parameters()),
        source=digest(ROOT / "growth_train.py"),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, y = batch(rng, 56, rng.choice((10, 12, 14, 18, 22)))
        out = net(x, steps=y.size(1))
        loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                paths=int(((out.argmax(-1) == y) | (y == -100)).all(1).sum()),
            )
            print(row, flush=True)
            report["log"].append(row)
    path = ROOT / "adapters/n1_cursor.pt"
    torch.save(dict(model=net.state_dict(), vocabulary=EDGES + QUESTIONS), path)
    report["sha256"] = digest(path)
    (ROOT / "results/train_n1_cursor.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
