"""Fit feedback heads with hard negatives and a strict language development exclusion."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .interaction_read import NAME, PARENT, SCHEMA, Assessment, encode
from .interaction_read_data import make


def pack(rows, hold, dev):
    keys = sorted([key for key in rows if (key in hold) == dev], key=lambda k: (len(k), k))
    x = encode(keys)
    y = torch.tensor([[a.index(b) for a, b in zip(SCHEMA, rows[k], strict=True)] for k in keys])
    return x, y


@torch.inference_mode()
def check(net, test):
    x, y = test
    got = []
    for part in x.split(128):
        got.append(torch.stack([z.argmax(1) for z in net(part[:, : int(part.ne(0).sum(1).max())])], 1))
    q = torch.cat(got)
    return dict(
        n=len(y),
        exact=int((q == y).all(1).sum()),
        false_positive=int(((q[:, 0] != 0) & (y[:, 0] == 0)).sum()),
        heads=(q == y).sum(0).tolist(),
    )


def train(net, sources, model, parent, data, seed, steps, lr):
    path = ROOT / "adapters" / (model + ".pt")
    report = ROOT / "results" / ("train_" + model + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    r = Random(seed)
    train = []
    counts = Counter()
    for (rows, hold), weight in data:
        counts.update(v[0] for k, v in rows.items() if k not in hold)
        train.append((*pack(rows, hold, False), pack(rows, hold, True), weight))
    print(counts, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.007)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000055)
    net.train()
    stats = []
    t = monotonic()
    for i in range(1, steps + 1):
        x, y, _, _ = r.choices(train, [s[-1] for s in train])[0]
        size = min(len(y), 1850)
        off = r.randint(0, len(y) - size) if r.random() > 0.04 else r.choice((0, len(y) - size))
        idx = off + torch.randint(size, (92,))
        xx = x[idx]
        logits = net(xx[:, : int(xx.ne(0).sum(1).max())])
        loss = sum(
            w * F.cross_entropy(a, b) for a, b, w in zip(logits, y[idx].T, (1.55, 1.0, 1.0), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i % 750 == 0 or i == steps:
            row = dict(
                step=i,
                seconds=round(monotonic() - t, 2),
                loss=round(float(loss.detach()), 7),
                checks=[check(net.eval(), v) for _, _, v, _ in train],
            )
            print(row, flush=True)
            stats.append(row)
            net.train()
    with path.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=SCHEMA), f)
    info = dict(
        params=sum(a.numel() for a in net.parameters()),
        seed=seed,
        steps=steps,
        lr=lr,
        streams=[(len(y), w) for _, y, _, w in train],
        counts=counts,
        stats=stats,
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
        sha256=digest(path),
        sources={
            k: digest(ROOT / k)
            for k in [
                Path(__file__).name,
                "interaction_read.py",
                "interaction_read_data.py",
                "interaction_read_audit.py",
                *sources,
            ]
        },
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


def run(seed=937173):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(Assessment.expand(), [], NAME, PARENT, [(make(seed), 1)], seed, 4950, 0.00118)


if __name__ == "__main__":
    run()
