"""Calibrate sparse associative weights on simulated stream lifetimes, with a fixed independent seed."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .durability import Durability, features


def stream(n, gen):
    def u(*shape):
        return torch.rand(*shape, generator=gen)

    sessions = (1 + u(n) ** 1.4 * 15).long()
    gaps = (1 + u(n, 15).pow(3) * 21).floor() * (torch.arange(1, 16)[None] < sessions[:, None])
    average = gaps.sum(1) / (sessions - 1).clamp_min(1)
    impact = u(n).pow(1.5)
    conflict = u(n) < 0.21
    age = (u(n).square() * 421).floor()
    noise = (u(n).pow(3.0) * 5000).floor()
    # Supervise on noisy survival, not the date of any user event. Very
    # dispersed observations help less than moderately spaced ones.
    spacing = 1 + 0.28 * torch.log1p(average) - 0.02 * gaps.amax(1)
    days = sessions.float()
    lifetime = (
        (3.4 * days.pow(1.65) + 5) * (1 + 1.7 * impact) * spacing * (1.0 - 0.26 * conflict.float())
    )
    work = age + noise / 41
    probability = torch.sigmoid(4.5 * (lifetime.log1p() - work.log1p()))
    recall = u(n) < probability
    return (
        features(sessions, gaps.sum(1), impact, conflict, average, gaps.amax(1)),
        age,
        noise,
        recall,
        probability,
    )


def train():
    torch.manual_seed(64017)
    torch.set_num_threads(1)
    net = Durability()
    gen = torch.Generator().manual_seed(519924)
    optim = torch.optim.AdamW(net.parameters(), lr=0.007)
    n = 4600
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optim, n, eta_min=0.0005)
    for i in range(n):
        x, t, m, y, _ = stream(320, gen)
        loss = F.binary_cross_entropy_with_logits(net(x, t, m), y.float())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        x, t, m, y, p = stream(16384, torch.Generator().manual_seed(19253))
        pred = net(x, t, m).sigmoid()
        tests = dict(
            n=len(t),
            accuracy=float(((pred >= 0.5) == y).float().mean()),
            mean_error=float((pred - p).abs().mean()),
            brier=float((pred - y.float()).square().mean()),
            no_time=float(((net(x, torch.zeros_like(t), m) > 0) == y).float().mean()),
            no_history=float(
                ((net(x.mean(0, keepdim=True).expand_as(x), t, m) > 0) == y).float().mean()
            ),
            no_interference=float(((net(x, t, torch.zeros_like(m)) > 0) == y).float().mean()),
            monotone=bool(
                ((net(x, t + 1, m) <= net(x, t, m)) & (net(x, t, m + 1) <= net(x, t, m))).all()
            ),
        )
    dst = ROOT / "adapters/n1_durability.pt"
    torch.save(dict(schema=1, model=net.state_dict()), dst)
    info = dict(
        steps=n,
        streams=n * 320,
        params=sum(p.numel() for p in net.parameters()),
        seed=64017,
        training=digest(Path(__file__)),
        module=digest(ROOT / "durability.py"),
        weight=digest(dst),
        validation=tests,
        scope="Artificial recall lifetimes only. Does not measure human-like memory.",
    )
    print(info)
    (ROOT / "results/train_n1_durability.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
