"""A second parse of a missing cue, without a second memory or textual history.

The older boundary reader cannot write. Its address is mapped into the new
encoder's geometry, then compared with the very same live weights.
"""

import json
from dataclasses import replace

import torch

from .native_evidence import Evidence
from .native_phase import PhaseTrace
from .native_plastic import CHANNELS, FLOOR, GROUP, MARGIN, unpack
from .native_trace import WRITE_SCALE, batch
from .native_trace_fit import REPORT, STORE, digest
from .native_visit_probe import load as visit_load


class Revisit(Evidence):
    @torch.no_grad()
    def read(self, question):
        decision = super().read(question)
        if decision.evidence or decision.action not in ("partial", "missing", "recall"):
            return decision
        item = batch(self.fw.tokenizer, [question])
        out = self.alternative(item)
        # Agreement on the domain and the fact that this is a question
        # precedes looking for any value. No disclosure from other domains.
        if int(out.role[0].argmax()) != 1:
            return decision
        from .native_trace import FIELDS

        if FIELDS[int(out.field[0, 0].argmax())] != decision.field:
            return decision
        mapped = self.net.bind(item, out.field, out.spans)[0, 0]
        score, idx, mass, _, slow, *_ = self.evaluate(mapped)
        if score < MARGIN or float(mass[idx]) < FLOOR:
            return decision
        action, confidence, *_ = self.inspect(question, score, float(mass[idx]))
        if action != "recall":
            return decision
        w = slice(idx * GROUP, (idx + 1) * GROUP)
        mem = self.memory
        content = unpack((mem.live_W2[w] - mem.W2_init[w]) / WRITE_SCALE)
        state = content @ self.net.lift[:, :CHANNELS].T
        return replace(
            decision,
            states=state,
            action="recall",
            evidence=True,
            confidence=confidence,
            signal=score,
            strength=float(mass[idx]),
            consolidation=float(slow[idx]),
        )


def load():
    rt, info, ledger = visit_load("v10")
    v7 = STORE / "native_trace_v7.pt"
    cfg = json.loads((REPORT / "native_trace_fit_v7.json").read_text(encoding="utf8"))
    if digest(v7) != cfg["sha256"]:
        raise ValueError("unverified alternate")
    raw = torch.load(v7, map_location="cpu", weights_only=True)
    if any(not set(v).issubset(ledger[k]) for k, v in raw["ledger"].items()):
        raise ValueError("unknown parent material")
    new = Revisit(rt.fw, rt.net, rt.status, rt.expression)
    model = PhaseTrace(rt.fw.model.tok_emb.weight, rt.memory.W1_init)
    model.load_state_dict(raw["state"], strict=True)
    new.alternative = model.eval().requires_grad_(False)
    info.update(alternate=cfg["sha256"])
    return new, info, ledger
