"""Which participant has the floor, which capability is being asked about?"""

import torch
from torch import nn

from .invitation_turn import TURNS, Speakers
from .neural_dialogue import restore
from .reverie import LIMIT, encode

NAME = "n1_contact"
ACTIONS = TURNS + (
    "ability",
    "withhold",
    "unsure",
    "check",
    "solitude",
    "difficulty",
    "withdraw",
    "thinking",
)


class Contact(Speakers):
    def __init__(self):
        super().__init__()
        self.read[-1] = nn.Linear(96, len(ACTIONS))

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["acts"] != ACTIONS:
            raise ValueError("contact actions")
        m = cls()
        m.load_state_dict(data["model"])
        return m.eval()

    @torch.inference_mode()
    def readout(self, text):
        if len(text) > LIMIT:
            return "pass", 0.0
        p = self(encode([text])).softmax(1)[0]
        i = int(p.argmax())
        score = float(p[1] + p[2]) if i in (1, 2) else float(p[i])
        return ACTIONS[i], score
