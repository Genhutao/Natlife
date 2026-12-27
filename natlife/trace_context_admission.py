"""Joint experience admission, amendment and queries, scoped to the latest turn.

Accepted operations are parameter updates on the existing numeric event bank.
The encoder has no record text, prior answer, user identifier or test labels.
A proposed edit, unlike an assertion, can point to *two* spans in the same
field. It names the displaced operand separately from its replacement.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .occasion_model import ASK, DAYS, PERIODS, WEATHER, WORDS, Reading
from .occasion_verify_model import LIMIT, Verifier, encode

NAME = "n1_trace_context_admission"
PARENT = "n1_trace_context_shared_a"
ACTS = ("defer", "query", "habit", "record", "amend")
TAGS = (*WORDS, "prior")
LABELS = (ACTS, ASK, DAYS, PERIODS, WEATHER)
SCHEMA = ("experience-admission-1", LABELS, TAGS)


@dataclass(frozen=True)
class Decision:
    act: str
    score: float
    frame: Reading | None = None
    previous: str = ""


class Admission(nn.Module):
    def __init__(self, seed=None):
        super().__init__()
        base = seed or Verifier()
        for role in ("embed", "stem", "layers", "attend", "reduce", "context", "local"):
            setattr(self, role, getattr(base, role))
        self.frame = nn.Linear(144, sum(map(len, LABELS)) + len(TAGS))
        self.tag = nn.Linear(48, len(TAGS) + 1)
        self.global_mix = nn.Sequential(nn.Linear(144, 64), nn.SiLU(), nn.Linear(64, 64))
        self.relative = nn.Sequential(nn.Conv1d(64, 64, 3, padding=3, dilation=3), nn.SiLU(),
                                      nn.Conv1d(64, 64, 1))
        if seed:
            self._seed(seed)

    @torch.no_grad()
    def _seed(self, seed):
        from .trace_context_shared import LABELS as initial

        for layer, old in ((self.frame, seed.frame), (self.tag, seed.tag)):
            for param, baseline in ((layer.weight, old.weight), (layer.bias, old.bias)):
                if layer is self.tag:
                    param[:len(baseline)].copy_(baseline)
                    continue
                left = right = 0
                for current, start in zip((*LABELS, TAGS), (*initial, WORDS), strict=True):
                    for i, label in enumerate(start):
                        param[left + current.index(label)].copy_(baseline[right + i])
                    left += len(current)
                    right += len(start)
        # Start from an identity transfer. This residual can later condition
        # token-local features on a second, distal view of the utterance.
        self.relative[-1].weight.zero_()
        self.relative[-1].bias.zero_()

    def forward(self, ids):
        valid = ids.ne(0).unsqueeze(1)
        x = F.silu(self.stem(self.embed(ids).transpose(1, 2))) * valid
        for layer in self.layers:
            x = (x + F.silu(layer(x))) * valid
        attention = self.attend(x).masked_fill(~valid, -1e4).softmax(-1)
        global_view = torch.cat(
            ((attention @ x.transpose(1, 2)).flatten(1), x.masked_fill(~valid, -1e4).amax(-1)), -1
        )
        state = self.reduce(global_view)
        features = x + self.relative(x * self.global_mix(state).sigmoid().unsqueeze(2)) * valid
        local = F.silu(self.local(features) + self.context(state).unsqueeze(-1))
        return (
            *self.frame(state).split((*map(len, LABELS), len(TAGS)), -1),
            self.tag(local.transpose(1, 2)),
        )

    @classmethod
    def load(cls, name):
        if not name.startswith(NAME + "_") or not name[len(NAME) + 1:].isalnum():
            raise ValueError("unrecognized experience admission reader")
        data = restore(name)
        if data["schema"] != SCHEMA:
            raise ValueError("admission schema mismatch")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
            return Decision("unknown", 0.)
        *heads, mask, tags = self(encode([text]))
        scores = [z[0].softmax(-1).max(-1) for z in heads]
        mode, target, day, period, weather = (int(s.indices) for s in scores)
        act = ACTS[mode]
        fallback = Decision(act, float(scores[0].values))
        if not mode or (act in ("record", "amend")) != (target == 0):
            return fallback
        if (act == "habit" and day) or (act == "amend" and (day or period or weather)):
            return fallback
        support, sequence = tags[0, 1:-1].softmax(-1).max(-1)
        conf = min(float(mask[0].abs().sigmoid().min()), float(support.min()),
                   *(float(s.values) for s in scores))
        slots, spans = [], []
        for i, field in enumerate(TAGS, 1):
            loc = sequence.eq(i).nonzero(as_tuple=True)[0]
            if bool(len(loc)) != bool(mask[0, i - 1] > 0):
                return fallback
            if not len(loc):
                slots.append("")
                spans.append((0, 0))
                continue
            a, b = int(loc[0]), int(loc[-1])
            if b - a + 1 != len(loc) or field == ASK[target]:
                return fallback
            slots.append(text[a:b+1])
            spans.append((a+1, b+1))
        old = slots.pop()
        spans.pop()
        if old and act != "amend":
            return fallback
        if act == "amend" and (sum(bool(v) for v in slots) != 1 or (old and old in slots)):
            return fallback
        if not (any(slots) or day or period or weather):
            return fallback
        value = Reading(act, ASK[target], DAYS[day], period, weather, tuple(slots), conf, tuple(spans))
        return Decision(act, float(scores[0].values), value, old)
