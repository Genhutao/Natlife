"""Interpolate consecutive fine-tunes of a single invitation recognizer."""

import json

import torch

from .concept_train import ROOT
from .continual import digest
from .initiative_model import EXTRA, Openness


def merge():
    names = ("n1_willing", "n1_courtesy", "n1_perspective")
    weights = (0.25, 0.60, 0.15)
    m = Openness()
    parents = [ROOT / "adapters" / (n + ".pt") for n in names]
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in parents]
    if any(r["signals"] != EXTRA for r in states):
        raise ValueError("different label spaces")
    with torch.no_grad():
        state = {
            k: sum(w * r["model"][k] for w, r in zip(weights, states, strict=True))
            for k in m.state_dict()
        }
        m.load_state_dict(state)
    path = ROOT / "adapters" / "n1_timing.pt"
    tmp = path.with_suffix(".ready")
    torch.save(dict(model=m.state_dict(), signals=EXTRA), tmp)
    tmp.replace(path)
    report = dict(
        mixture=dict(zip(names, weights)),
        parents={k: digest(p) for k, p in zip(names, parents)},
        sha256=digest(path),
    )
    (ROOT / "results" / "train_n1_timing.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    merge()
