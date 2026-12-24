"""Tune native phase reads on independently varied predicate and cue order."""

import argparse
import json

import torch

from .native_clause_data import curriculum
from .native_phase_fit import Phase
from .native_trace import CAP, SEED
from .native_trace_fit import REPORT, STORE, digest, fingerprint, train


class Clause(Phase):
    lr = 0.00048
    sources = (*Phase.sources, "native_clause_data.py", "native_clause_fit.py")

    def initialize(self, net, ledger, blocked):
        path = STORE / "native_trace_v2.pt"
        report = json.loads((REPORT / "native_trace_fit_v2.json").read_text(encoding="utf8"))
        if digest(path) != report["sha256"]:
            raise ValueError("different starting weights")
        blob = torch.load(path, weights_only=True, map_location="cpu")
        net.load_state_dict(blob["state"], strict=True)
        for k in ledger:
            ledger[k].update(blob["ledger"][k])
        prior = REPORT / "native_trace_probe_v2.json"
        detail = json.loads(prior.read_text(encoding="utf8"))
        self.hold = set()
        for group in detail["groups"].values():
            for row in group:
                blocked.update(map(fingerprint, row["events"]))
                if not row["question_overlap"]:
                    self.hold.add(fingerprint(row["question"]))
        for row in detail["histories"]["0"]["rows"]:
            blocked.update(map(fingerprint, [row["old"], *row["events"]]))
            self.hold.add(fingerprint(row["question"]))
        from .spoken_holdout import negatives

        blocked.update(map(fingerprint, negatives()))
        # make_batch tests events before insertion. Also filter old-stream
        # questions below. The old ledger remains an explicit lower bound.
        self.parent = set(ledger["query"])
        return dict(architecture="phase", parent=report["sha256"], exclusions=digest(prior))

    def extend(self, samples, r, blocked, ledger, totals):
        keep = []
        for a, b in samples + curriculum(r):
            if max(len(a[0]), len(b[0])) >= CAP:
                totals["too_long"] += 1
                continue
            x, y = fingerprint(a[0]), fingerprint(b[0])
            if x in blocked or y in blocked or y in self.hold:
                if y not in self.parent:
                    ledger["query"].discard(y)
                totals["excluded"] += 1
                continue
            ledger["event"].add(x)
            ledger["query"].add(y)
            keep.append((a, b))
        samples[:] = keep


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v3")
    p.add_argument("--steps", type=int, default=4750)
    p.add_argument("--seed", type=int, default=SEED + 671)
    train(**vars(p.parse_args()), curriculum=Clause())
