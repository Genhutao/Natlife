"""Continue v5 using aligned counterfactuals, keeping all probes out of training."""

import argparse
import ast
import json

import torch

from .native_alignment_data import curriculum
from .native_boundary_data import extras
from .native_boundary_fit import Boundaries
from .native_clause_data import curriculum as clauses
from .native_discourse_data import contrastive
from .native_trace import CAP, SEED
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, labels, train


def exclusions(report):
    """Return normalized hashes only. Include negatives, controls and both sides."""
    from .spoken_holdout import negatives

    words = set(negatives()) | set(report["distractors"])
    for rows in (*report["groups"].values(), report["histories"]["0"]["rows"]):
        for row in rows:
            words.update(row["events"])
            words.add(row["question"])
            if "old" in row:
                words.add(row["old"])
    # The original probe stores the activation flags for its literal absent
    # queries, but not their text. Extract those inputs for exclusion only.
    tree = ast.parse((ROOT / "native_trace_probe.py").read_text(encoding="utf8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "read" and node.args and isinstance(node.args[0], ast.Constant):
                words.add(node.args[0].value)
    return {fingerprint(text) for text in words}


def margin(logits, targets):
    """Penalize a close rival even when a boundary wins by a small margin."""
    top, ids = logits.topk(2, -1)
    rival = torch.where(ids[..., 0] == targets, top[..., 1], top[..., 0])
    truth = logits.gather(-1, targets[..., None]).squeeze(-1)
    return (2.5 + rival - truth).relu()


class Alignment(Boundaries):
    sources = (*Boundaries.sources, "native_alignment_data.py", "native_alignment_fit.py",
               "native_trace_probe.py", "spoken_holdout.py")
    lr = 0.00029

    def initialize(self, net, ledger, blocked):
        path = STORE / "native_trace_v5.pt"
        cfg = json.loads((REPORT / "native_trace_fit_v5.json").read_text(encoding="utf8"))
        probe = REPORT / "native_trace_probe_v5.json"
        detail = json.loads(probe.read_text(encoding="utf8"))
        if digest(path) != cfg["sha256"] or detail["weights"]["trace"] != cfg["sha256"]:
            raise ValueError("v5 checkpoint and report disagree")
        for name, expected in cfg["info"]["training_inputs"].items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"changed v5 training source {name}")
        raw = torch.load(path, weights_only=True, map_location="cpu")
        if raw["info"] != cfg["info"] or raw["info"]["architecture"] != "phase":
            raise ValueError("unexpected parent metadata")
        net.load_state_dict(raw["state"], strict=True)
        for side in ledger:
            ledger[side].update(raw["ledger"][side])
        blocked.update(exclusions(detail))
        self.inherited = {k: blocked.intersection(v) for k, v in ledger.items()}
        self.trained_events = set(ledger["event"])
        return dict(architecture="phase", parent=cfg["sha256"], development=digest(probe),
                    protected=len(blocked), parent_protected={k: len(v) for k, v in self.inherited.items()},
                    exclusion_policy="Reject a match on either side, including the old familiar questions.")

    def filter_pairs(self, pairs, blocked, ledger, totals):
        keep = []
        for event, query in pairs:
            x, y = fingerprint(event[0]), fingerprint(query[0])
            if x in blocked or y in blocked or max(len(event[0]), len(query[0])) >= CAP:
                # make_batch pre-records base rows. Undo provisional entries
                # without erasing any example the parent or this run trained on.
                if x not in self.trained_events:
                    ledger["event"].discard(x)
                if y in blocked and y not in self.inherited["query"]:
                    ledger["query"].discard(y)
                totals["excluded"] += 1
                continue
            ledger["event"].add(x)
            self.trained_events.add(x)
            ledger["query"].add(y)
            keep.append((event, query))
        for side in ledger:
            if blocked.intersection(ledger[side]) != self.inherited[side]:
                raise RuntimeError("held-out text entered the training ledger")
        return keep

    def extend(self, samples, r, blocked, ledger, totals):
        # Replay all prior sources, using only their generative training paths.
        samples.extend(r.sample(list(extras(r)), 6))
        samples.extend(r.sample(clauses(r), 7))
        samples.extend(r.sample(contrastive(r), 8))
        samples.extend(curriculum(r))
        samples[:] = self.filter_pairs(samples, blocked, ledger, totals)

    def contrast(self, net, out, samples):
        target = torch.tensor([labels(row) for pair in samples for row in pair])
        endpoints = target[:, 3:]
        cost = margin(out.spans.flatten(1, 3), endpoints)
        focus = endpoints.ne(0).float()
        local = (cost * focus).sum() / focus.sum().clamp_min(1)
        rejection = margin(out.role, target[:, 0]).mean()
        return super().contrast(net, out, samples) + 0.28 * local + 0.15 * rejection


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v6")
    p.add_argument("--steps", type=int, default=3750)
    p.add_argument("--seed", type=int, default=SEED + 1273)
    train(**vars(p.parse_args()), curriculum=Alignment())
