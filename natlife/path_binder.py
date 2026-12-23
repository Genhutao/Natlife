"""Ground a sentence once, then predict a short sequence of relation reads.

The query encoder never sees an earlier event. Its small recurrent head may
stop after the first relation, or request up to two additional relations.
The next subject comes from dynamic weights, not from a decoded prompt.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .native_binding import FIELDS, ROLES, SLOTS, SPANS, Binder, Proposal
from .neural_dialogue import restore
from .timeline import batch_text, decode

PATH_NAME = "n1_native_paths"
STEPS = 2


@dataclass(frozen=True)
class Intent:
    cues: tuple[Proposal, ...]
    following: tuple[str, ...]
    confidence: float


class PathBinder(Binder):
    def __init__(self):
        super().__init__()
        self.initial = nn.Linear(240, 72)
        self.input = nn.Linear(len(FIELDS), 48)
        self.transition = nn.GRUCell(48, 72)
        self.choose = nn.Linear(72, len(FIELDS))

    def forward(self, ids):
        mask = ids.gt(0).unsqueeze(-1)
        x = self.norm(self.tok(ids)) * mask
        for layer in self.stages:
            x = layer(x, mask)
        att = self.att(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        context = self.reduce((att @ x).flatten(1))
        raw = self.out(F.silu(self.local(x) + self.attend(context)[:, None]))
        spans = raw.masked_fill(~mask, -1e4).transpose(1, 2)
        fields = self.fields(context).view(len(ids), SLOTS, len(FIELDS))
        state = self.initial(context).tanh()
        current = fields[:, 0]
        sequence = []
        for _ in range(STEPS):
            state = self.transition(self.input(current.softmax(-1)), state)
            current = self.choose(state)
            sequence.append(current)
        return self.roles(context), fields, spans, torch.stack(sequence, dim=1)

    @classmethod
    def load(cls, name=PATH_NAME):
        ck = restore(name)
        if ck["layout"] != (ROLES, FIELDS, SLOTS, SPANS, STEPS):
            raise ValueError("wrong relational layout")
        model = cls()
        model.load_state_dict(ck["model"])
        return model.eval()

    @torch.inference_mode()
    def interpret(self, text):
        if not isinstance(text, str) or not 0 < len(text) <= 94:
            return None
        ids, n = batch_text([text])
        if int(n[0]) > 96:
            return None
        roles, fields, spans, actions = self(ids)
        p, op = roles[0].softmax(-1).max(-1)
        role = ROLES[int(op)]
        if role == "none":
            return None
        p_field, field = fields[0].softmax(-1).max(-1)
        p_span, span = spans[0].softmax(-1).max(-1)
        parts = span.view(SLOTS, SPANS, 2).tolist()
        refs = []
        for i, k in enumerate(field.tolist()):
            if k == 0:
                continue
            values = []
            for start, end in parts[i]:
                if start == end == 0:
                    values.append("")
                elif 1 <= start <= end < int(n[0]) - 1:
                    try:
                        values.append(decode(ids[0, start : end + 1].tolist()))
                    except UnicodeDecodeError:
                        break
                else:
                    break
            if len(values) != SPANS or bool(values[2]) != (role == "write"):
                continue
            conf = min(float(p), float(p_field[i]), float(p_span.view(SLOTS, -1)[i].amin()))
            refs.append(Proposal(role, FIELDS[k], *values, conf))
        if not refs or (role == "read" and len(refs) != 1):
            return None
        follows = []
        confidence = float(p)
        if role == "read":
            prob, choice = actions[0].softmax(-1).max(-1)
            for a, b in zip(prob.tolist(), choice.tolist(), strict=True):
                confidence = min(confidence, a)
                if b == 0:
                    break
                follows.append(FIELDS[b])
            confidence = min(confidence, refs[0].confidence)
        return Intent(tuple(refs), tuple(follows), confidence)

    def propose(self, text):
        # The one-step projection API cannot use an intermediate as an answer.
        prediction = self.interpret(text)
        return prediction.cues if prediction and not prediction.following else ()
