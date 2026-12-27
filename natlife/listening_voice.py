"""Finite compositional N1 response decoder. Source values come from the listener."""

import torch
from torch import nn
from torch.nn import functional as F

from .listening import EFFORT, EVENTS, MOOD
from .neural_dialogue import restore

STYLE = 2
STAMP = "◇"
OPEN = (*EFFORT, "time", "delay")
PARTS = tuple(
    (role, key)
    for role, keys in (
        ("opening", OPEN),
        ("result", EVENTS),
        ("reading", EVENTS),
        ("action", EVENTS),
        ("feeling", MOOD),
        ("status", ("cancel",)),
        ("minimal", EVENTS),
        ("edit", ("correct", "clarify")),
    )
    for key in keys
)
SCHEMA = (PARTS, STYLE, STAMP)
NAME = "n1_listening_voice_4"


class ListeningVoice(nn.Module):
    def __init__(self, chars, length):
        super().__init__()
        self.chars = tuple(chars)
        self.project = nn.Sequential(nn.Linear(len(PARTS) + STYLE, 144), nn.SiLU(), nn.Linear(144, 144))
        self.pos = nn.Embedding(length, 144)
        self.emit = nn.Sequential(
            nn.Linear(144, 192),
            nn.SiLU(),
            nn.Linear(192, 112),
            nn.SiLU(),
            nn.Linear(112, len(chars) + 2),
        )

    def forward(self, frames):
        concept, variant = frames.unbind(1)
        x = torch.cat((F.one_hot(concept, len(PARTS)), F.one_hot(variant, STYLE)), 1).float()
        return self.emit(F.silu(self.project(x)[:, None] + self.pos.weight[None]))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible listening voice")
        model = cls(ck["alphabet"], ck["length"])
        model.load_state_dict(ck["model"])
        return model.eval()

    @torch.inference_mode()
    def say(self, choice, variant=0):
        plan = []
        if choice.effort:
            key = choice.effort
            if choice.duration:
                key = {"effort": "time", "wait": "delay"}[key]
            plan.append(("opening", key))
        plan.append(("result", choice.event))
        # A stated feeling supersedes a guess based on a typical outcome.
        if choice.feeling:
            plan.append(("feeling", choice.feeling))
        elif choice.request != "idea":
            plan.append(("reading", choice.event))
        if choice.request == "idea":
            plan.append(("action", choice.event))
        return self.render(plan, variant, choice.duration)

    @torch.inference_mode()
    def render(self, plan, variant, duration=""):
        index = torch.tensor([(PARTS.index(part), variant % STYLE) for part in plan])
        prob, rows = self(index).softmax(-1).max(-1)
        pieces = []
        for scores, seq in zip(prob, rows.tolist(), strict=True):
            if 1 not in seq:
                return ""
            end = seq.index(1)
            if not end or 0 in seq[:end] or float(scores[: end + 1].min()) < 0.65:
                return ""
            pieces.append("".join(self.chars[i - 2] for i in seq[:end]))
        text = "".join(pieces)
        if text.count(STAMP) != int(bool(duration)):
            return ""
        return text.replace(STAMP, duration)
