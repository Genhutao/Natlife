"""A small recurrent memory for quoted emotions, earlier roles and the current response disposition.

The network selects source rows without decoding their contents. A gathered
episode retains its speaker, name bits and source number as an atomic unit.
"""

from dataclasses import dataclass
from datetime import date

import torch
from torch import nn
from torch.nn import functional as F

from .cast_memory import WIDTH, decode_payload, encode_payload
from .dialogue_state import MOODS
from .neural_dialogue import entity_tensor, restore

REGISTERS = ("recent", "earliest", "previous", "today", "yesterday", "last_role", "agent")
SELF = ("settled", "concerned", "upbeat", "alert", "rested")
ACTS = (
    "ordinary",
    "listen",
    "advice",
    "task_start",
    "task_fail",
    "task_done",
    "deny",
    "correct",
    "idle",
)
N = len(REGISTERS)
D = WIDTH + len(MOODS) + len(SELF)
CUT = 0.40


@dataclass(frozen=True)
class State:
    day: date
    rows: torch.Tensor

    def access(self, key):
        row = self.rows[REGISTERS.index(key)]
        strength = float(row[WIDTH - 1])
        if strength < CUT:
            return None
        value, number = decode_payload(row[None, :WIDTH])
        if not number:
            return None
        if key == "last_role":
            return "role", value, number, strength
        if key == "agent":
            style = SELF[int(row[-len(SELF) :].argmax())]
        else:
            style = MOODS[int(row[WIDTH : WIDTH + len(MOODS)].argmax())]
        return style, entity_tensor(None), number, strength

    def attitude(self):
        trace = self.access("agent")
        return trace[0] if trace else SELF[0]


def features(mood, action, role, lag, back, occupied):
    # The source-date report is different from the time elapsed since the last input.
    one = lambda x, n: F.one_hot(x, n).float()
    return torch.cat(
        (
            one(mood, len(MOODS)),
            one(action, len(ACTS)),
            role[:, None].float(),
            one(lag.clamp(0, 2), 3),
            back[:, None].float(),
            occupied.float(),
        ),
        -1,
    )


class Imprint(nn.Module):
    def __init__(self):
        super().__init__()
        d = len(MOODS) + len(ACTS) + 5 + N
        self.event = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.gate = nn.Linear(96, N * (N + 4))
        self.disposition = nn.Linear(96, len(SELF))
        self.forget = nn.Linear(96, N * 2)

    def forward(self, x):
        h = self.event(x)
        return (
            self.gate(h).reshape(-1, N, N + 4),
            self.disposition(h),
            F.softplus(self.forget(h).reshape(-1, N, 2)),
        )

    @classmethod
    def load(cls):
        d = restore("n1_imprint")
        if (d["registers"], d["feelings"], d["acts"], d["responses"]) != (REGISTERS, MOODS, ACTS, SELF):
            raise ValueError("wrong temporal model")
        net = cls()
        net.load_state_dict(d["model"])
        return net.eval()

    @torch.inference_mode()
    def advance(
        self, state, day, turn, *, mood="neutral", action="ordinary", role=None, back=False, ablate=""
    ):
        if turn < 1 or (state is not None and state.day > day):
            raise ValueError("invalid episode ordering")
        gap = (day - state.day).days if state is not None else 0
        old = torch.zeros(N, D) if state is None else state.rows
        if action == "idle" and not gap:
            return state
        cue = features(
            torch.tensor([MOODS.index(mood)]),
            torch.tensor([ACTS.index(action) if action in ACTS else 0]),
            torch.tensor([role is not None]),
            torch.tensor([gap]),
            torch.tensor([back]),
            old[None, :, WIDTH - 1] >= CUT,
        )
        address, style, rates = self(cue)
        elapsed = old.new_tensor([gap, int(action != "idle")])
        fading = (rates[0] @ elapsed).neg().exp()[:, None]
        if ablate == "decay":
            fading = torch.ones_like(fading)
        rows = old * fading
        if ablate == "history":
            rows = torch.zeros_like(rows)
        fresh = torch.zeros(4, D)
        payload = encode_payload(entity_tensor("情"), turn)
        fresh[0, :WIDTH] = payload[0]
        fresh[0, WIDTH + MOODS.index(mood)] = 1
        if role is not None:
            fresh[1, :WIDTH] = encode_payload(role, turn)[0]
        fresh[2, :WIDTH] = payload[0]
        fresh[2, -len(SELF) :] = style[0].softmax(-1)
        pick = address[0].argmax(-1)
        bank = torch.cat([rows, fresh])
        selected = bank.index_select(0, pick)
        # Never attribute a sensation, utterance or episode to a null/mismatched donor.
        valid = selected[:, WIDTH - 1 : WIDTH] >= 0.02
        return State(day, torch.where(valid, selected, torch.zeros_like(selected)))
