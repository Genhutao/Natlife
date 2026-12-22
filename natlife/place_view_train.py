"""Train a compact neural question frame for reported location events."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_train import batch
from .concept_train import ROOT
from .continual import digest
from .place_view import SCHEMA, Lens
from .place_view_lessons import sample


def run(name="n1_place_view", steps=4800, seed=188733, transfer=False):
    maker = sample
    if transfer:
        from .place_view_transfer import sample as maker

        name, steps, seed = "n1_place_view_transfer", 3600, 921776
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    src = random.Random(seed)
    net = Lens.load().train() if transfer else Lens.start()
    net.emb.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.00075 if transfer else 0.00155, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000105)
    history = []
    acc = total = 0
    for i in range(1, steps + 1):
        x, gold = batch([maker(src) for _ in range(32)])
        pred = net(*x)
        categorical = [
            F.cross_entropy(p, y, label_smoothing=0.008) for p, y in zip(pred[:3], gold[:3], strict=True)
        ]
        ptr = F.cross_entropy(pred[3].flatten(0, 1), gold[3].flatten(), reduction="none")
        loss = sum(categorical) + 2 * (ptr * torch.where(gold[-1].flatten() > 0, 3.0, 0.38)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            good = torch.stack(
                [(z.argmax(-1) == y).view(32, -1).all(-1) for z, y in zip(pred, gold, strict=True)]
            )
            acc += int(good.all(0).sum())
            total += 32
        if i == 1 or i % 250 == 0 or i == steps:
            history.append(dict(step=i, correct=acc, count=total))
            print(i, acc, total, flush=True)
            acc = total = 0
    torch.save(dict(model=net.state_dict(), schema=SCHEMA), path)
    results = dict(
        seed=seed,
        steps=steps,
        items=steps * 32,
        train=history,
        trainable=sum(p.numel() for p in params),
        source=digest(Path(__file__)),
        curriculum=digest(ROOT / "place_view_lessons.py"),
        sha256=digest(path),
        transfer=digest(ROOT / "place_view_transfer.py") if transfer else None,
        parent=digest(ROOT / "adapters" / "n1_place_view.pt") if transfer else None,
        scope="Synthetic in-training observation counts, no generalization claim.",
    )
    report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--transfer", action="store_true")
    run(**vars(p.parse_args()))
