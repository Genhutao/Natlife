"""Train the current-event reader. No evaluation data or private conversations."""

import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .claims import SCHEMA, ClaimReader, code
from .claims_lessons import sample
from .concept_train import ROOT
from .continual import digest


def batch(rows):
    gold = tuple(torch.tensor(column) for column in zip(*(r.target() for r in rows), strict=True))
    return code([r.text for r in rows]), gold


def run(name, base, seed, steps, size, rate, vary=False, follow=False, wide=False):
    maker = sample
    if vary:
        from .claims_variants import alternate

        maker = alternate
    if follow:
        from .claims_follow import sample as with_quotes

        maker = with_quotes
    if wide:
        from .claims_wide import sample as with_variety

        maker = with_variety
    if not name.startswith("n1_claims") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    dest = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or dest.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    net = ClaimReader.load(base) if base else ClaimReader.start()
    net.train()
    net.emb.requires_grad_(False)
    params = [x for x in net.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.07)
    history = []
    start = monotonic()
    correct = 0
    count = 0
    for i in range(1, steps + 1):
        rows = [maker(rng) for _ in range(size)]
        x, targets = batch(rows)
        pred = net(*x)
        fields = [
            F.cross_entropy(y, t, label_smoothing=0.008)
            for y, t in zip(pred[:3], targets[:3], strict=True)
        ]
        pointer = F.cross_entropy(pred[-1].flatten(0, 1), targets[-1].flatten(), reduction="none")
        loss = sum(fields) + 2.0 * (pointer * torch.where(targets[-1].flatten() > 0, 1.8, 0.5)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            ok = torch.stack(
                [(o.argmax(-1) == t).view(size, -1).all(-1) for o, t in zip(pred, targets, strict=True)]
            ).all(0)
            correct += int(ok.sum())
            count += size
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(step=i, n=count, exact=correct, elapsed=round(monotonic() - start, 1))
            history.append(row)
            print(row, flush=True)
            count = correct = 0
    torch.save(dict(schema=SCHEMA, model=net.state_dict()), path)
    report = dict(
        steps=steps,
        seed=seed,
        rate=rate,
        size=size,
        parent=base or "n1_sprout_clues",
        parent_sha256=digest(ROOT / "adapters" / ((base or "n1_sprout_clues") + ".pt")),
        trainable=sum(x.numel() for x in params),
        samples=size * steps,
        sha256=digest(path),
        files={
            p.name: digest(p)
            for p in [
                Path(__file__),
                ROOT / "claims_lessons.py",
                ROOT / "claims.py",
                *([ROOT / "claims_variants.py"] if vary or follow or wide else []),
                *([ROOT / "claims_follow.py"] if follow or wide else []),
                *([ROOT / "claims_wide.py"] if wide else []),
                ROOT / "quantity_net.py",
            ]
        },
        train=history,
        scope="Synthetic current-event training counts. No generalization claim.",
    )
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_claims")
    p.add_argument("--seed", type=int, default=865216)
    p.add_argument("--steps", type=int, default=4450)
    p.add_argument("--rate", type=float, default=0.00165)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--base", default="")
    p.add_argument("--vary", action="store_true")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--wide", action="store_true")
    run(**vars(p.parse_args()))
