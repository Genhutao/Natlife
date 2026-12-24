"""Learned radial similarity between an utterance and the native fast columns.

Only the comparison changes. Stored addresses remain the 512-dimensional
v10 cues, including those written before the metric was fitted. The same
comparison controls binding, conflict, interference, reads and rereads.
"""

import json

import torch
from torch import nn
from torch.nn import functional as F

from .native_plastic import FLOOR, retention
from .native_revisit import Revisit
from .native_revisit import load as load_parent
from .native_trace import DIM
from .native_trace_fit import REPORT, ROOT, STORE, digest

NAME = "native_metric_v1"


class Metric(nn.Module):
    """PSD quadratic distance with a diagonal and a low-rank residual.

    The scalar-only model is a control for global similarity calibration.
    No input strings, task IDs, thresholds or answer values are features.
    """

    def __init__(self, rank=24):
        super().__init__()
        self.scale = nn.Parameter(torch.full((DIM if rank else 1,), -0.43275))
        self.factor = nn.Linear(DIM, rank, bias=False) if rank else None
        if rank:
            nn.init.normal_(self.factor.weight, std=0.0005)

    def energy(self, left, right):
        delta = F.normalize(left, dim=-1) - F.normalize(right, dim=-1)
        distance = (delta.square() * F.softplus(self.scale)).sum(-1)
        if self.factor is not None:
            distance = distance + self.factor(delta).square().sum(-1)
        return distance

    def forward(self, left, right):
        return torch.exp(-self.energy(left, right))


class Learned(Revisit):
    def __init__(self, parent, metric):
        super().__init__(parent.fw, parent.net, parent.status, parent.expression)
        self.alternative = parent.alternative
        self.metric = metric

    def evaluate(self, cue):
        key, fast, slow, fresh = self.columns()
        strength = retention(fast, slow)
        similarities = self.metric(key, cue)
        best, idx = similarities.masked_fill(strength < FLOOR, -1.0).max(0)
        return float(best), int(idx), strength, fast, slow, fresh, key, similarities


def load():
    meta = json.loads((REPORT / (NAME + ".json")).read_text(encoding="utf8"))
    path = STORE / (NAME + ".pt")
    if digest(path) != meta["sha256"]:
        raise ValueError("unexpected metric weights")
    for name, fp in meta["sources"].items():
        if digest(ROOT / name) != fp:
            raise ValueError("changed training source " + name)
    rt, info, ledger = load_parent()
    if info["trace"] != meta["parent"]:
        raise ValueError("unexpected cue reader")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["parent"] != info["trace"] or blob["cases"] != meta["sources"]["native_metric_cases.py"]:
        raise ValueError("mismatched parent or test material")
    ledger["metric"] = set(blob["inputs"])
    models = {}
    for name, rank in meta["ranks"].items():
        metric = Metric(rank)
        metric.load_state_dict(blob["weights"][name], strict=True)
        models[name] = Learned(rt, metric.eval().requires_grad_(False))
    return rt, models, dict(**info, metric=meta["sha256"]), ledger
