"""Retain earlier time and scope contrasts by averaging one adjacent pair of fits."""

import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_read import SCHEMA, Assessment
from .interaction_read_fit import check, pack
from .interaction_tone_fit import NAME as CHILD
from .interaction_tone_fit import PARENT, dataset

NAME = "n1_interaction_mean"


@torch.no_grad()
def combine(before, after):
    for (n, p), (m, q) in zip(before.named_parameters(), after.named_parameters(), strict=True):
        if n != m or p.shape != q.shape:
            raise ValueError("unaligned checkpoints")
        p.lerp_(q, 0.5)
    return before.eval()


def run():
    torch.set_num_threads(2)
    path = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    net = combine(Assessment.load(PARENT), Assessment.load(CHILD))
    checks = [check(net, pack(rows, test, True)) for (rows, test), _ in dataset(831937)]
    with path.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=SCHEMA), f)
    info = dict(
        params=sum(p.numel() for p in net.parameters()),
        checks=checks,
        method="Equal parameter average of consecutive aligned fits. No new gradient step. Selected after development review.",
        sha256=digest(path),
        sources={
            n: digest(ROOT / n)
            for n in [Path(__file__).name, "interaction_tone_fit.py", "interaction_read_fit.py"]
        },
        weights={n: digest(ROOT / "adapters" / (n + ".pt")) for n in [PARENT, CHILD]},
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")
    print(checks)


if __name__ == "__main__":
    run()
