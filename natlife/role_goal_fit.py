"""Train a self-contained event reader. No history strings are presented to the reader."""

import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_examples import sample
from .role_goal_model import GROUPS, LABELS, Scene
from .verbatim import encode


def objective(model, rows, general=False):
    ids = encode([z.text for z in rows])
    if general:
        ids = ids.masked_fill((torch.rand(ids.shape) < 0.035) & ids.ne(0), 1)
    bounds = torch.tensor([z.bounds for z in rows])
    ys = [
        torch.tensor([labels.index(getattr(z, k)) for z in rows])
        for labels, k in zip(GROUPS, ("intent", "obstacle", "mood"), strict=True)
    ]
    joints = torch.ones(len(rows), dtype=torch.bool)
    total = 0
    for scores, target, coef in zip(model(ids), (*ys, bounds), (1.1, 0.8, 0.8, 2.1), strict=True):
        ce = F.cross_entropy(
            scores.flatten(0, -2),
            target.flatten(),
            reduction="none",
            label_smoothing=0.0 if general and target.ndim > 1 else 0.001,
        )
        if target.ndim > 1:
            ce = ce * (1 + 1.1 * target.flatten().gt(0))
        total = total + coef * ce.mean()
        joints &= scores.argmax(-1).eq(target).reshape(len(rows), -1).all(-1)
    return total, joints


def train(name, base, seed, steps, size, rate, general=False):
    if general:
        from .role_goal_diverse import sample as make
    else:
        make = sample
    if not name.startswith("n1_role_goal") or not name.replace("_", "").isalnum():
        raise ValueError("invalid output")
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    r = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = (Scene.load(base) if base else Scene.warm()).train()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.009)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    stats = {
        "name": name,
        "parent": base or "n1_polarity",
        "seed": seed,
        "steps": steps,
        "batch": size,
        "rate": rate,
        "log": [],
        "params": sum(v.numel() for v in model.parameters()),
        "sources": {n: digest(ROOT / ("role_goal_" + n + ".py")) for n in ("fit", "examples", "model")},
    }
    if general:
        stats["sources"]["diverse"] = digest(ROOT / "role_goal_diverse.py")
    t = monotonic()
    hits = total = 0
    for i in range(1, steps + 1):
        rows = [make(r) for _ in range(size)]
        opt.zero_grad(set_to_none=True)
        loss, exact = objective(model, rows, general)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.35, error_if_nonfinite=True)
        opt.step()
        sch.step()
        hits += int(exact.sum())
        total += size
        if i == 1 or i % 250 == 0 or i == steps:
            status = {
                "step": i,
                "time": round(monotonic() - t, 2),
                "loss": round(float(loss.detach()), 5),
                "exact": hits,
                "count": total,
            }
            print(status, flush=True)
            stats["log"].append(status)
            hits = total = 0
        if i in {1500, steps}:
            dest = path if i == steps else path.with_name(name + "_draft.pt")
            tmp = dest.with_suffix(".pending")
            torch.save({"model": model.state_dict(), "labels": LABELS}, tmp)
            tmp.replace(dest)
    stats["sha256"] = digest(path)
    (ROOT / "results" / ("role_goal_train_" + name + ".json")).write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_role_goal")
    p.add_argument("--base")
    p.add_argument("--seed", type=int, default=623811)
    p.add_argument("--steps", type=int, default=5600)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--rate", type=float, default=0.0012)
    p.add_argument("--general", action="store_true")
    train(**vars(p.parse_args()))
