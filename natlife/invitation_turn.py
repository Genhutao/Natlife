"""Recognize yielding the floor, wanting it oneself, or mentioning either."""

import torch
from torch import nn

from .invitation import ACTS, Invitation
from .neural_dialogue import restore
from .reverie import LIMIT, encode

NAME = "n1_floor_speakers"
TURNS = ACTS + ("take",)


class Speakers(Invitation):
    def __init__(self):
        super().__init__()
        self.read[-1] = nn.Linear(96, len(TURNS))

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["acts"] != TURNS:
            raise ValueError("turn mismatch")
        m = cls()
        m.load_state_dict(d["model"])
        return m.eval()

    @torch.inference_mode()
    def readout(self, text):
        if len(text) > LIMIT:
            return "pass", 0.0
        p = self(encode([text])).softmax(1)[0]
        i = int(p.argmax())
        score = float(p[1] + p[2]) if i in (1, 2) else float(p[i])
        return TURNS[i], score
