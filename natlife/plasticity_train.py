"""Train a shared optimizer across streams of partial, redundant and contradictory observations."""

import json
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .plasticity import Consolidator


def world(b, n, m):
    # The underlying regularity occasionally changes. Encounter order and vocabulary differ every batch.
    pattern = torch.randint(m, (b, 1))
    other = (pattern + torch.randint(1, m, (b, 1))) % m
    time_idx = torch.arange(n)[None, :]
    change = time_idx >= torch.randint(1, n * 2, (b, 1))
    y = torch.where(change, other, pattern)
    contaminated = torch.rand(b, n) < torch.rand(b, 1).square() * 0.48
    value = torch.where(contaminated, torch.randint(m, (b, n)), y)
    novel = torch.rand(b, n) > torch.rand(b, 1) * 0.77
    novel[:, 0] = True
    days = torch.randint(1, 5, (b, n)) * (torch.rand(b, n) > torch.rand(b, 1) * 0.96) * novel
    days[:, 0] = 0
    age = (torch.rand(b, n) ** 5 * 62).floor()
    # Teach restraint with separate examples and separate days. Conflicts cost more than a repeat.
    target = F.one_hot(value, m).float()
    freq = novel.long().cumsum(1)
    elapsed = days.cumsum(1)
    sessions = (days > 0).long().cumsum(1) + 1
    temporal = (elapsed[:, :, None] - elapsed[:, None, :]).clamp_min(0)
    distance = (freq[:, :, None] - freq[:, None, :]).clamp_min(0)
    valid = torch.ones(n, n, dtype=torch.bool).tril()[None] & novel[:, None]
    teacher = (torch.exp(-0.26 * distance - 0.015 * temporal) * valid) @ target
    strength, winner = teacher.max(-1)
    mass = teacher.sum(-1)
    consistent = strength / mass.clamp_min(0.001) >= 0.715
    stable = (freq >= 3) & (sessions >= 3) & consistent & (age <= 14 + sessions.clamp_max(10) * 3)
    return target, days.float(), novel.float(), age, stable, winner


def train(steps=5700):
    torch.set_num_threads(1)
    torch.manual_seed(784215)
    net = Consolidator()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00025)
    start = time.monotonic()
    report = dict(
        seed=784215,
        steps=steps,
        batch=96,
        members=14,
        parameters=sum(p.numel() for p in net.parameters()),
        training=digest(ROOT / "plasticity_train.py"),
        architecture=digest(ROOT / "plasticity.py"),
        log=[],
    )
    for i in range(1, steps + 1):
        target, gap, novel, age, ok, y = world(96, 14, 6)
        state = net.start(target[:, 0])
        pred = []
        belief = []
        for t in range(target.size(1)):
            state = net.observe(state, target[:, t], gap[:, t], novel[:, t])
            q, p = net.predict(state, age[:, t])
            pred.append(q)
            belief.append(p)
        logits = torch.stack(pred, 1)
        conf = torch.stack(belief, 1)
        loss = F.binary_cross_entropy_with_logits(conf, ok.float()) + F.cross_entropy(
            logits.transpose(1, 2), y
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 300 == 0 or i == steps:
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 6),
                decisions=int(((conf > 0) == ok).sum()),
                correct=int(((logits.argmax(-1) == y) & ok).sum()),
                eligible=int(ok.sum()),
            )
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters/n1_plastic.pt"
    torch.save(dict(model=net.state_dict()), path)
    report["sha256"] = digest(path)
    (ROOT / "results/train_n1_plastic.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
