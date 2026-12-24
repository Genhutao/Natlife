"""Continue v1 with attribute binding and same-relation competition."""

import argparse
import json

import torch

from .native_phase import PhaseTrace
from .native_phase_data import additional
from .native_trace import CAP, SEED
from .native_trace_fit import REPORT, STORE, digest, fingerprint, train


class Phase:
    network = PhaseTrace
    lr = 0.00071
    sources = PhaseTrace.sources

    def initialize(self, net, ledger, blocked):
        original = STORE / "native_trace_v1.pt"
        info = json.loads((REPORT / "native_trace_fit_v1.json").read_text(encoding="utf8"))
        if info["sha256"] != digest(original):
            raise ValueError("unverified parent")
        raw = torch.load(original, weights_only=True, map_location="cpu")
        missing, extra = net.load_state_dict(raw["state"], strict=False)
        if set(missing) != {"sensitivity", "shift"} or extra:
            raise ValueError("changed schema")
        # All normalized input overlap is measured against the entire lineage.
        for k in ledger:
            ledger[k].update(raw["ledger"][k])
        prior = REPORT / "native_trace_probe_v1.json"
        d = json.loads(prior.read_text(encoding="utf8"))
        for rows in d["groups"].values():
            for row in rows:
                blocked.update(map(fingerprint, row["events"]))
        for row in d["histories"]["0"]["rows"]:
            blocked.update(map(fingerprint, [row["old"], *row["events"]]))
        from .spoken_holdout import negatives

        blocked.update(map(fingerprint, negatives()))
        return dict(architecture="phase", parent=info["sha256"], exclusion_report=digest(prior))

    def extend(self, samples, r, blocked, ledger, totals):
        for a, b in additional(r):
            if max(len(a[0]), len(b[0])) >= CAP:
                totals["too_long"] += 1
                continue
            if any(fingerprint(x[0]) in blocked for x in (a, b)):
                totals["blocked_events"] += 1
                continue
            ledger["event"].add(fingerprint(a[0]))
            ledger["query"].add(fingerprint(b[0]))
            samples.append((a, b))

    def contrast(self, net, out, samples):
        ids = [
            (i, a[0][:3])
            for i, ((_, a), (_, b)) in enumerate(samples)
            if a and b and a[0][:3] == b[0][:3]
        ]
        if not ids:
            return out.cue.sum() * 0
        # Queries see the full matrix of competing writes. Give more weight to
        # false retrievals within one relation. Repetitions are not negatives.
        pos = torch.tensor([i * 2 for i, _ in ids])
        codes = out.cue[:, 0]
        steps = torch.randint(12, (1, 1)).expand(len(ids), 1)
        w = net.w1()
        k = net.phi(codes[pos, None], steps, w)[:, 0, 0]
        q = net.phi(codes[pos + 1, None], steps, w)[:, 0, 0]
        gram = q @ k.T
        same = torch.tensor([[x == y for _, x in ids] for _, y in ids])
        near = torch.tensor([[x[0] == y[0] for _, x in ids] for _, y in ids])
        miss = (gram - 1).square() * same
        spill = gram.square() * (~same)
        return (
            miss.sum() / same.sum()
            + 6 * (spill * near).sum() / (near & ~same).sum().clamp_min(1)
            + spill.mean()
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="v2")
    p.add_argument("--steps", type=int, default=3700)
    p.add_argument("--seed", type=int, default=SEED + 116)
    train(**vars(p.parse_args()), curriculum=Phase())
