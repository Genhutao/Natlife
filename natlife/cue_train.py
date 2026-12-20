"""Fit evidence calibration on near-colliding person cues and dated episodes."""

import json

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .fast_episode import CueRetention


def train():
    torch.set_num_threads(2)
    torch.manual_seed(887)
    model = CueRetention()
    opt = torch.optim.AdamW(model.parameters(), lr=0.014, weight_decay=0.0004)
    for _ in range(2800):
        gap = torch.randint(0, 32, (384,)).float()
        vivid = torch.rand(384) < 0.25
        present = torch.rand(384) < 0.85
        cued = torch.rand(384) < 0.6
        correct = torch.rand(384) < 0.55
        strength = (
            model.decay(gap[:, None])[torch.arange(384), vivid.long()]
            * present
            * (0.95 + torch.rand(384) * 0.05)
        )
        # Correct and incorrect pairs include adjacent variants with 3/4 characters in common.
        negative = torch.where(
            torch.rand(384) < 0.5, torch.randn(384) * 0.15, 0.46 + torch.rand(384) * 0.43
        )
        match = torch.where(correct & present, 0.95 + torch.rand(384) * 0.05, negative)
        available = (gap <= torch.randint(4, 11, (384,))) | vivid
        target = present & torch.where(cued, correct, available)
        logits = model.score(strength, match, cued.float())
        loss = F.binary_cross_entropy_with_logits(logits, target.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    path = ROOT / "adapters" / "n1_cue.pt"
    torch.save(dict(model=model.state_dict()), path)
    report = dict(
        seed=887,
        steps=2800,
        synthetic=True,
        rows=2800 * 384,
        sha256=digest(path),
        half_life_days=(0.69314718 / F.softplus(model.rate)).tolist(),
        loss=loss.item(),
    )
    print(report, flush=True)
    (ROOT / "results" / "train_n1_cue.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
