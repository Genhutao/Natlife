"""Disambiguate naming, addressing, an imitated sound and a quoted operand.

One shared convolutional reader and pointer. The only contextual input to
the heads is whether a call has a still-supported voice. No utterance table.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .moment import LIMIT, Moment, inputs
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller

NAME = "n1_word_use"
ACTIONS = (
    "pass",
    "my_name",
    "ask_my_name",
    "erase_my_name",
    "recite",
    "call",
    "ask_sound",
    "new_problem",
)
COUNTS = ("none", "once", "twice", "thrice")
SCHEMA = (ACTIONS, COUNTS)
COPY = ("recite", "my_name")
CUTOFF = 0.94


@dataclass(frozen=True)
class Use:
    action: str
    count: str
    word: str
    confidence: float


PHRASES = (("ask_sound", "new_problem"), VARIANTS)


class Voice(Speller):
    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["phrases"] != PHRASES:
            raise ValueError("incompatible text schema")
        model = cls(PHRASES, *ck["dictionary"])
        model.load_state_dict(ck["voice"])
        return model.eval()


class Words(nn.Module):
    def __init__(self):
        super().__init__()
        m = Moment()
        self.emb = m.emb
        self.ordinal = m.ordinal
        self.position = m.position
        self.convs = m.convs
        self.attention = m.attention
        self.drop = m.dropout
        self.readout = nn.Sequential(nn.Linear(56 * 7, 160), nn.SiLU(), nn.Dropout(0.075))
        self.action = nn.Sequential(nn.Linear(160 + 2, 96), nn.SiLU(), nn.Linear(96, len(ACTIONS)))
        self.count = nn.Linear(160, len(COUNTS))
        self.combine = nn.Conv1d(56, 80, 1)
        self.frame = nn.Linear(160, 80)
        self.boundary = nn.Conv1d(80, 2, 1)

    @classmethod
    def warm(cls):
        from .imitation import Imitation

        old = Imitation.load()
        model = cls()
        for key in ("emb", "ordinal", "position", "convs", "attention"):
            getattr(model, key).load_state_dict(getattr(old, key).state_dict())
        return model

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible word-use reader")
        obj = cls()
        obj.load_state_dict(ck["model"])
        return obj.eval()

    def forward(self, ids, order, context):
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        n = pos[:, -1:].clamp_min(1)
        loc = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        z = (self.emb(ids) + self.ordinal(order) + self.position(loc)) * valid
        z = z.transpose(1, 2)
        mask = valid.transpose(1, 2)
        for conv in self.convs:
            z = (z + self.drop(torch.nn.functional.silu(conv(z)))) * mask
        weights = self.attention(z).masked_fill(~mask, -1e4).softmax(-1)
        h = self.readout(torch.cat([(weights @ z.transpose(1, 2)).flatten(1), z.amax(2)], 1))
        endpoints = self.boundary(
            torch.nn.functional.silu(self.combine(z) + self.frame(h)[:, :, None])
        ).masked_fill(~mask, -1e4)
        scores = self.action(torch.cat((h, context * 6), 1))
        return scores, self.count(h), endpoints[:, 0], endpoints[:, 1]

    @torch.inference_mode()
    def read(self, text, supported=False):
        text = text.strip()
        if not 0 < len(text) <= LIMIT:
            return
        context = torch.tensor([[not supported, supported]], dtype=torch.float)
        logits = self(*inputs([text]), context)
        choices = [v[0].softmax(-1).max(0) for v in logits]
        act, count, left, right = [int(x.indices) for x in choices]
        mode = ACTIONS[act]
        confidence = float(choices[0].values)
        if not act:
            return
        word = ""
        if mode in COPY:
            if not 0 <= left <= right < len(text):
                return
            confidence = min(confidence, float(choices[2].values), float(choices[3].values))
            word = text[left : right + 1]
        if mode == "call":
            if not supported or not count:
                return
            confidence = min(confidence, float(choices[1].values))
        if confidence >= CUTOFF:
            return Use(mode, COUNTS[count] if mode == "call" else "none", word, confidence)
