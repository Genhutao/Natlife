"""Choose whether to act on a recognized request using social and task state.

The policy has no access to operands, tokens, predicted answer, or a transcript.
It sees invitation, affect, competing demands and the result of its last choice.
Its two transient channels carry play and the cost of putting a request off.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .dialogue_state import ROLES
from .neural_dialogue import restore
from .response_attitude import ACTS

NAME = "n1_willingness"
ACTIONS = ("answer", "tease", "describe", "offer", "quiet", "clarify", "why", "cancel", "decline", "ack")
FEATURES = (
    "strict",
    "missing",
    "pending",
    "concern",
    "delight",
    "curiosity",
    "occupation",
    "repeat",
    "previous_no",
    "previous_yes",
    "elapsed",
)
DIM = len(FEATURES) + len(ROLES) + len(ACTS)
SCHEMA = (ACTIONS, FEATURES, ROLES, ACTS)


@dataclass(frozen=True)
class Disposition:
    state: tuple = (0.0, 0.0)
    role: str = "none"
    turn: int = 0
    day: int = 0
    at: float = 0.0
    source: int = 0


class Willingness(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(DIM + 2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.update = nn.Linear(64, 2)
        self.policy = nn.Sequential(nn.Linear(66, 64), nn.SiLU(), nn.Linear(64, len(ACTIONS)))

    def forward(self, x, memory):
        h = self.mix(torch.cat([x, memory], -1))
        next_state = self.update(h).sigmoid()
        return self.policy(torch.cat([h, next_state], -1)), next_state

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("will schema")
        m = cls()
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def choose(self, role, act, memory, **inputs):
        if set(inputs) != set(FEATURES):
            raise ValueError("incomplete perception")
        x = [
            *(float(i == role) for i in ROLES),
            *(float(i == act) for i in ACTS),
            *(float(inputs[k]) for k in FEATURES),
        ]
        logits, carry = self(torch.tensor([x]), torch.tensor([memory], dtype=torch.float32))
        p, k = logits[0].softmax(-1).max(0)
        return ACTIONS[int(k)], float(p), tuple(carry[0].tolist())
