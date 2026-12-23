"""Retain exact modifier boundaries without punishing spans on out-of-scope turns."""

import json
import random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .occasion_clauses import clause
from .occasion_hint import GROUPS, MODES, NAME, TARGETS, HintReader
from .occasion_hint_fit import batches
from .occasion_hint_precision import VERSION as PARENT
from .occasion_hint_precision import nouns
from .occasion_hint_scope import dataset
from .reverie import LIMIT, encode

VERSION = NAME + "_clauses"


def front(r, n):
    rows = {}
    for _ in range(n):
        tagged, m, k, t = clause(r)[1]
        mask = []
        keep = False
        text = ""
        for c in tagged:
            if c in "<>":
                keep = c == "<"
            else:
                text += c
                mask.append(int(keep))
        if len(text) <= LIMIT:
            rows[text] = ((MODES.index(m), k, TARGETS.index(t)), mask + [-100] * (LIMIT - len(text)))
    x = list(rows)
    r.shuffle(x)
    return encode(x), torch.tensor([rows[s][0] for s in x]), torch.tensor([rows[s][1] for s in x])


def train(seed=568131, steps=1800):
    path = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    X = dataset(random.Random(seed), 53000)
    Y = batches(seed + 5, 81000)
    Z = nouns(random.Random(seed + 1), 39000)
    V = front(random.Random(seed + 154), 79800)
    x, y, z = [torch.cat(xs) for xs in zip(V, X, Y, Z, strict=True)]
    z[y[:, 0].eq(0)] = -100
    validation = 4096
    blocked = {row.numpy().tobytes() for row in x[:validation]}
    train_ids = torch.tensor(
        [i for i in range(validation, len(x)) if x[i].numpy().tobytes() not in blocked]
    )
    net = HintReader.load(PARENT).train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00083)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00009)
    log = []
    for i in range(1, steps + 1):
        idx = train_ids[torch.randint(len(train_ids), (96,))]
        *outputs, tags = net(x[idx])
        loss = sum(F.cross_entropy(q, y[idx, j]) for j, q in enumerate(outputs)) + 5.0 * F.cross_entropy(
            tags, z[idx]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 400 == 0 or i == steps:
            with torch.inference_mode():
                batch = [net.eval()(v) for v in x[:validation].split(256)]
                *p, ta = [torch.cat(q) for q in zip(*batch, strict=True)]
                right = torch.stack(
                    [q.argmax(1).eq(y[:validation, j]) for j, q in enumerate(p)]
                    + [(ta.argmax(1).eq(z[:validation]) | z[:validation].eq(-100)).all(1)],
                    1,
                )
                log.append(dict(step=i, hits=right.sum(0).tolist(), joint=int(right.all(1).sum())))
                print(log[-1], flush=True)
                net.train()
    with path.open("xb") as dst:
        torch.save(dict(model=net.state_dict(), schema=(MODES, GROUPS, TARGETS)), dst)
    info = dict(
        seed=seed,
        rows=len(train_ids),
        validation=validation,
        stats=log,
        sha256=digest(path),
        source=digest(ROOT / "occasion_hint_clauses.py"),
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
    )
    report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
