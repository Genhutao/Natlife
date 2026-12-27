"""Condition interpretation on the last grounded event, never the last reply string."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .listening import CUES, EVENTS, Link, ListenEncoder, Listener, Trace
from .listening_joint import JOINT, LABELS, SharedEncoder
from .listening_voice import ListeningVoice
from .neural_dialogue import restore
from .quantity_net import code

MOVES = ("pass", "correct", "recap", "cancel", "clarify")
SCHEMA = ("listening-edit-1", JOINT, MOVES)
PARENT = "n1_listen_spoken113"
NAME = "n1_listen_edits"


@dataclass(frozen=True)
class Episode(Trace):
    # Only already selected concepts and source ids. No text or prompt prefix.
    answer: object = None


@dataclass(frozen=True)
class Edit:
    move: str
    event: str
    strength: float


class EditEncoder(SharedEncoder):
    def __init__(self):
        super().__init__()
        d = self.meaning.out_features
        self.meaning = nn.Linear(self.meaning.in_features, d + 64)
        # A learned transition from an attended earlier concept and the new
        # utterance. No flip table or list of words is used at inference.
        self.memory = nn.Linear(len(EVENTS), 64, bias=False)
        self.fuse = nn.Sequential(
            nn.Linear(192, 128), nn.SiLU(), nn.LayerNorm(128), nn.Linear(128, len(MOVES) + len(EVENTS))
        )

    @classmethod
    def transfer(cls, weights):
        model = cls()
        state = model.state_dict()
        for k, v in weights.items():
            z = state[k]
            if k.startswith("meaning."):
                z = z[: len(CUES) + len(LABELS)]
            z.copy_(v)
        return model

    def multi(self, ids, numeric, previous=None):
        z, ptr = ListenEncoder.forward(self, ids, numeric)
        cue, timing, now = z.split((len(CUES), len(LABELS), 64), -1)
        if previous is None:
            return cue, ptr, timing
        memory = self.memory(F.one_hot(previous, len(EVENTS)).float())
        y = self.fuse(torch.cat((now, memory, now * memory), -1))
        return cue, ptr, timing, y[:, : len(MOVES)], y[:, len(MOVES) :]

    def joint(self, ids, numeric):
        return self.multi(ids, numeric)

    @torch.inference_mode()
    def edits(self, texts, events):
        if len(events) != len(texts) or not all(0 < len(s) <= 94 for s in texts):
            raise ValueError("invalid clues")
        _, _, _, moves, results = self.multi(
            *code(texts), torch.tensor([EVENTS.index(e) for e in events])
        )
        p, k = moves.softmax(1).max(1)
        v, j = results.softmax(1).max(1)
        out = []
        for i, op in enumerate(k.tolist()):
            score = float(p[i])
            move = MOVES[op]
            fact = ""
            if move == "correct":
                score = min(score, float(v[i]))
                fact = EVENTS[int(j[i])]
            out.append(Edit(move, fact, score))
        return out


def load(tag):
    if not tag.startswith(NAME):
        from .listening_joint import load as older

        return older(tag)
    ck = restore(tag)
    if ck["schema"] != SCHEMA:
        raise ValueError("incompatible edited reader")
    reader = EditEncoder()
    reader.load_state_dict(ck["reader"])
    link = Link()
    link.load_state_dict(ck["link"])
    return Listener(reader.eval(), link.eval(), ListeningVoice.load())
