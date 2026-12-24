"""Train on minimally contrasted counterfactuals, attribution and long constituents."""

import argparse
import json

import torch

from .native_clause_fit import Clause
from .native_discourse_data import contrastive
from .native_trace import SEED
from .native_trace_fit import REPORT, STORE, digest, train


class Discourse(Clause):
    sources = (*Clause.sources, "native_discourse_data.py", "native_discourse_fit.py")
    lr = 0.00043

    def initialize(self, net, ledger, blocked):
        # Retain all exclusions made by the third curriculum.
        info = super().initialize(net, ledger, blocked)
        prior = REPORT / "native_trace_probe_v3.json"
        path = STORE / "native_trace_v3.pt"
        cfg = json.loads((REPORT / "native_trace_fit_v3.json").read_text(encoding="utf8"))
        if digest(path) != cfg["sha256"] or cfg["info"]["parent"] != info["parent"]:
            raise ValueError("wrong lineage")
        blob = torch.load(path, weights_only=True, map_location="cpu")
        net.load_state_dict(blob["state"], strict=True)
        for k in ledger:
            ledger[k].update(blob["ledger"][k])
        self.parent = set(ledger["query"])
        return {**info, "parent": cfg["sha256"], "development": digest(prior)}

    def extend(self, samples, r, blocked, ledger, totals):
        samples.extend(contrastive(r))
        super().extend(samples, r, blocked, ledger, totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v4")
    p.add_argument("--steps", type=int, default=5150)
    p.add_argument("--seed", type=int, default=SEED + 774)
    train(**vars(p.parse_args()), curriculum=Discourse())
