"""Continued native training with random entity-boundary interference."""

import argparse
import json

import torch

from .native_boundary_data import extras
from .native_discourse_fit import Discourse
from .native_trace import SEED
from .native_trace_fit import REPORT, STORE, digest, train


class Boundaries(Discourse):
    sources = (*Discourse.sources, "native_boundary_data.py", "native_boundary_fit.py")
    lr = 0.00032

    def initialize(self, net, ledger, blocked):
        info = super().initialize(net, ledger, blocked)
        prior = REPORT / "native_trace_probe_v4.json"
        path = STORE / "native_trace_v4.pt"
        cfg = json.loads((REPORT / "native_trace_fit_v4.json").read_text(encoding="utf8"))
        if digest(path) != cfg["sha256"] or cfg["info"]["parent"] != info["parent"]:
            raise ValueError("wrong lineage")
        blob = torch.load(path, weights_only=True, map_location="cpu")
        net.load_state_dict(blob["state"], strict=True)
        for k in ledger:
            ledger[k].update(blob["ledger"][k])
        self.parent = set(ledger["query"])
        return {**info, "parent": cfg["sha256"], "development": digest(prior)}

    def extend(self, samples, r, blocked, ledger, totals):
        samples.extend(extras(r))
        super().extend(samples, r, blocked, ledger, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v5")
    p.add_argument("--steps", type=int, default=5300)
    p.add_argument("--seed", type=int, default=SEED + 1037)
    train(**vars(p.parse_args()), curriculum=Boundaries())
