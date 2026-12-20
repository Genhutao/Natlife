"""Synthetic retention preferences, deliberately separate from accuracy on natural text."""

import json

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .fast_episode import Retention


def train():
    torch.set_num_threads(2)
    torch.manual_seed(740)
    m = Retention()
    opt = torch.optim.AdamW(m.parameters(), lr=0.04, weight_decay=0.001)
    for step in range(1600):
        gap = torch.randint(0, 32, (256,)).float()
        vivid = torch.rand(256) < 0.23
        observed = torch.rand(256) < 0.86
        cued = torch.rand(256) < 0.47
        present = torch.rand(256) < 0.62
        clarity = torch.rand(256) * 0.18 + 0.82
        strength = m.decay(gap[:, None])[torch.arange(256), vivid.long()] * observed * clarity
        match = torch.where(present & observed, 0.85 + torch.rand(256) * 0.15, 0.12 * torch.randn(256))
        # Policy targets, not fitted human data. A matched companion should help recall older items.
        available = (gap <= torch.randint(4, 11, (256,))) | vivid
        wanted = observed & torch.where(cued, present, available)
        logits = m.score(strength, match, cued.float())
        loss = F.binary_cross_entropy_with_logits(logits, wanted.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    parent = ROOT / "adapters" / "n1_episode.pt"
    path = ROOT / "adapters" / "n1_retention.pt"
    torch.save(dict(model=m.state_dict(), parent_sha256=digest(parent)), path)
    report = dict(
        seed=740,
        steps=1600,
        synthetic=True,
        rows=1600 * 256,
        sha256=digest(path),
        parent_sha256=digest(parent),
        half_life_days=(0.69314718 / F.softplus(m.rate)).tolist(),
        logit_weights=m.calibration.weight[0].tolist(),
        bias=float(m.calibration.bias.detach()[0]),
    )
    print(report)
    (ROOT / "results" / "train_n1_retention.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
