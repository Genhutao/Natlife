"""Audit an aligned midpoint with no additional trainable parameters."""

import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_boundary_fit import NAME as CHILD
from .interaction_boundary_fit import PARENT, streams
from .interaction_domains import evaluate
from .interaction_mean import combine
from .interaction_read import SCHEMA, Assessment
from .interaction_session import THRESHOLD

NAME = "n1_interaction_balanced"


def run():
    torch.set_num_threads(2)
    path = ROOT / "adapters" / (NAME + ".pt")
    out = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    m = combine(Assessment.load(PARENT), Assessment.load(CHILD))
    report = evaluate(m, streams(943225))
    with path.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=SCHEMA), f)
    info = dict(
        params=sum(p.numel() for p in m.parameters()),
        scope="One aligned midpoint vs. last fit. After development, no blind test. Same operating threshold.",
        threshold=THRESHOLD,
        sha256=digest(path),
        sources={
            n: digest(ROOT / n)
            for n in [
                Path(__file__).name,
                "interaction_mean.py",
                "interaction_domains.py",
                "interaction_boundary_fit.py",
            ]
        },
        weights={n: digest(ROOT / "adapters" / (n + ".pt")) for n in [PARENT, CHILD]},
        **report,
    )
    with out.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
