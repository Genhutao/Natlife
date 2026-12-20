"""Train the attention readout to distinguish a unique match from competing dates."""

import argparse
import json
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .link_readout import EvidenceReadout
from .timeline import DAYS


def samples(n, difficult=False):
    present = (torch.rand(n, DAYS, 2) > 0.18).float()
    mass = (
        present * (torch.rand(n, DAYS, 2) * 0.885 + 0.11)
        + (1 - present) * torch.rand(n, DAYS, 2) * 0.012
    )
    has_item = (torch.rand(n, 1) > 0.24).float()
    has_peer = ((torch.rand(n, 1) > 0.50) | (has_item < 0.5)).float()
    attrs = torch.cat((has_item, has_peer), dim=1)
    exact = torch.rand(n, DAYS, 2) < 0.012
    day = torch.randint(DAYS, (n,))
    rows = torch.arange(n)
    exact[rows, day] = True
    mass[rows, day] = torch.rand(n, 2) * 0.89 + 0.11
    duplicate = (day + torch.randint(1, DAYS, (n,))) % DAYS
    confusing = torch.rand(n) < 0.22
    exact[rows[confusing], duplicate[confusing]] = True
    if difficult:
        # Independent values rarely show up together at the end of the window.
        # Include correlated, nearly faded observations plus fresh competitors.
        ages = torch.arange(DAYS).float()
        faded = torch.exp(-ages * 0.075)
        weak = present * faded[None, :, None] + (1 - present) * torch.rand(n, DAYS, 2) * 0.008
        mass = torch.where(torch.rand(n, 1, 1) < 0.54, weak, mass)
        faint = torch.rand(n) < 0.4
        mass[rows[faint], day[faint]] = torch.rand(int(faint.sum()), 2) * 0.036 + 0.091
    # Near-misses include a single character mismatch or an extra trailing character.
    mismatch = (torch.rand(n, DAYS, 2) ** 0.7) * 0.946
    match = torch.where(exact, 0.991 + 0.009 * torch.rand(n, DAYS, 2), mismatch)
    target_none = torch.rand(n) < 0.25
    err = torch.randint(2, (n,))
    err = torch.where(has_item[:, 0] == 0, 1, torch.where(has_peer[:, 0] == 0, 0, err))
    match[rows[target_none], day[target_none], err[target_none]] = (
        torch.rand(int(target_none.sum())) * 0.945
    )
    unavailable = torch.rand(n) < 0.13
    mass[rows[unavailable], day[unavailable], torch.randint(2, (n,))[unavailable]] = 0.0
    # Previous-turn date confidence may be absent, precise, or contradicted.
    age = torch.ones(n, DAYS)
    constrained = torch.rand(n) < 0.4
    age[constrained] = 0
    offset = (torch.rand(n) < 0.23).long()
    age[rows[constrained], ((day + offset) % DAYS)[constrained]] = 1
    valid = (mass > 0.08).all(2) & (((match > 0.98) | (attrs[:, None] < 0.5)).all(2)) & (age > 0.5)
    indices = torch.where(valid.sum(1) == 1, valid.long().argmax(1), DAYS)
    age = age * (0.96 + 0.04 * torch.rand_like(age)) + (1 - age) * torch.rand_like(age) * 0.04
    inputs = torch.stack(
        (
            mass[:, :, 0],
            mass[:, :, 1],
            match[:, :, 0] * has_item,
            has_item.expand_as(age),
            match[:, :, 1] * has_peer,
            has_peer.expand_as(age),
            age,
        ),
        -1,
    )
    return inputs, indices


def train(steps=3100, difficult=False):
    if difficult:
        steps = 5600
    torch.manual_seed(4321)
    torch.set_num_threads(1)
    m = EvidenceReadout()
    opt = torch.optim.AdamW(m.parameters(), lr=0.008)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.0005)
    start = time.perf_counter()
    report = dict(
        steps=steps,
        seed=4321,
        parameters=sum(p.numel() for p in m.parameters()),
        examples=steps * 96,
        log=[],
    )
    for step in range(1, steps + 1):
        x, y = samples(96, difficult)
        z = m(x)
        loss = F.cross_entropy(z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step % 500 == 0 or step == steps:
            row = dict(
                step=step,
                exact=int((z.detach().argmax(-1) == y).sum()),
                loss=round(float(loss.detach()), 5),
                elapsed=round(time.perf_counter() - start, 1),
            )
            report["log"].append(row)
            print(row, flush=True)
    m.eval()
    with torch.no_grad():
        x, y = samples(4096, difficult)
        p = m(x).argmax(1)
        report["validation"] = dict(
            n=len(y),
            correct=int((y == p).sum()),
            wrong_date=int(((p != DAYS) & (y != p)).sum()),
            missed=int(((p == DAYS) & (y != p)).sum()),
        )
    print(report["validation"])
    path = ROOT / "adapters" / ("n1_link_match.pt" if difficult else "n1_link_read.pt")
    report["difficult"] = difficult
    tmp = path.with_suffix(".pending")
    torch.save(dict(model=m.state_dict()), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + path.stem + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--difficult", action="store_true")
    train(**vars(arg.parse_args()))
