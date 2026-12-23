"""A recurrent time-dependent model of social initiative.

Five activation directions and a scalar impulse survive a check. Between
events each direction follows its own learned continuous relaxation rate.
The clock only advances those dynamics. It never picks a line or a send time.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore

NAME = "n1_impulse"
MOTIVES = ("concern", "delight", "company", "curiosity", "imagination")
ACTIONS = ("stay", *MOTIVES)
DIM = len(MOTIVES)
CHANNELS = (*MOTIVES, "impulse")
SENSORS = (
    *MOTIVES,
    "input",
    "feedback",
    "prior_sends",
    "occupied",
    "permitted",
    "response_age",
    "evidence",
)
SCHEMA = (ACTIONS, CHANNELS, SENSORS)


class Impulse(nn.Module):
    def __init__(self):
        super().__init__()
        self.write = nn.Sequential(nn.Linear(DIM * 2, 56), nn.SiLU(), nn.Linear(56, DIM))
        self.kinetics = nn.Sequential(
            nn.Linear(2 * DIM + 1, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, DIM + 2)
        )
        self.control = nn.Sequential(
            nn.Linear(len(SENSORS) + len(CHANNELS), 80),
            nn.SiLU(),
            nn.Linear(80, 64),
            nn.SiLU(),
            nn.Linear(64, len(ACTIONS)),
        )
        self.attend = nn.Sequential(nn.Linear(len(CHANNELS) + 2, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, sensors, previous, seconds):
        x = sensors[:, :DIM]
        writing, spoke, sent, busy, permitted, age, evidence = sensors[:, DIM:].unbind(1)
        old = previous[:, :DIM]
        update = self.write(torch.cat((old, x), 1)).sigmoid()
        initial = old + (update - old) * writing[:, None]
        theta = self.kinetics(torch.cat((initial, x, sent[:, None]), 1))
        rate = F.softplus(theta[:, :DIM]) / 350.0
        trace = initial * torch.exp(-seconds[:, None] * rate)
        # Inhibition follows actual delivery, never merely offering an utterance.
        start = previous[:, -1] * (1 - spoke) * (1 - writing)
        target = theta[:, DIM].sigmoid()
        speed = F.softplus(theta[:, DIM + 1]) / 55.0
        impulse = target + (start - target) * torch.exp(-seconds * speed)
        current = torch.cat((trace, impulse[:, None]), 1)
        logits = self.control(torch.cat((sensors, current), 1))
        attention = self.attend(torch.cat((current, busy[:, None], age[:, None]), 1))
        return current, logits, attention, update, target, speed, rate

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible drive fields")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def advance(self, state, current, dt):
        inputs = torch.tensor([current], dtype=torch.float32)
        h = torch.tensor([state], dtype=torch.float32)
        values, decision, attention, *_ = self(inputs, h, torch.tensor([dt], dtype=torch.float32))
        confidence, act = decision[0].softmax(-1).max(0)
        return Choice(
            tuple(values[0].tolist()), ACTIONS[int(act)], float(confidence), int(attention[0].argmax())
        )


@dataclass(frozen=True)
class Choice:
    state: tuple
    act: str
    confidence: float
    depth: int
