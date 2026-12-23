"""Counterfactual traces that swap salience, order, redundancy and correction."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .gist import ATTRS, NAME, SIZE, TOPICS, Gist


def batch(n):
    index = torch.arange(SIZE)
    length = torch.randint(1, SIZE + 1, (n, 1))
    active = index < length
    t = torch.randint(len(TOPICS), (n, SIZE))
    cluster = torch.arange(len(TOPICS))
    cluster[TOPICS.index("talk")] = cluster[TOPICS.index("companion")]
    buckets = cluster[t]
    same = buckets.unsqueeze(1) == buckets.unsqueeze(2)
    ids = torch.randint(1, 3 * SIZE, (n, SIZE))
    links = (ids.unsqueeze(1) == ids.unsqueeze(2)) & ~torch.eye(SIZE, dtype=torch.bool).unsqueeze(0)
    links = links & active.unsqueeze(1) & active.unsqueeze(2)
    freshness = (index + 1 + torch.rand(n, SIZE) * 0.12) / length
    strength = torch.randint(0, 3, (n, SIZE)) * 0.5
    mood = torch.rand(n, SIZE) < 0.22
    corrected = torch.rand(n, SIZE) < 0.1
    feat = torch.stack((freshness, strength, mood.float(), corrected.float()), dim=2)
    count = (same & active.unsqueeze(1)).float().sum(2)
    # Training preference. Edited evidence and the recent emotional
    # state matter more than repetitions of a low-information greeting.
    salience = (
        freshness * 0.43
        + strength * 0.34
        + mood.float() * 0.23
        + corrected.float() * 0.35
        + 0.10 * links.float().amax(2)
        + count * 0.019
    )
    return (F.one_hot(t, len(TOPICS)).float(), feat, links.float(), active.float()), (
        salience,
        same.float(),
    )


def measure(net, held):
    args, (y, L) = held
    valid = args[-1].bool()
    both = valid.unsqueeze(1) & valid.unsqueeze(2)
    a, b = net(*args)
    aim = y.masked_fill(~valid, -1000)
    return dict(
        scenes=len(a),
        first=int(a.argmax(1).eq(aim.argmax(1)).sum()),
        pairs=int(both.sum()),
        pair_errors=int(((b.gt(0) != L.bool()) & both).sum()),
        error=float((a - y).abs()[valid].mean()),
    )


def run(seed=872910):
    dst = ROOT / "adapters" / (NAME + ".pt")
    out = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or out.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Gist()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    steps = 1850
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for step in range(steps):
        args, (y, pair) = batch(96)
        scores, similarity = net(*args)
        active = args[-1].bool()
        loss = F.mse_loss(scores[active], y[active]) + F.binary_cross_entropy_with_logits(
            similarity, pair
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    with torch.inference_mode():
        stats = measure(net.eval(), batch(2400))
    print(stats, flush=True)
    if stats["pair_errors"]:
        raise ValueError("ambiguous duplicate masks")
    with dst.open("xb") as f:
        torch.save(dict(schema=(TOPICS, SIZE, ATTRS), model=net.state_dict()), f)
    info = dict(
        seed=seed,
        steps=steps,
        scenes=steps * 96,
        held=stats,
        params=sum(p.numel() for p in net.parameters()),
        source=digest(Path(__file__)),
        model=digest(ROOT / "gist.py"),
        sha256=digest(dst),
    )
    with out.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    run()
