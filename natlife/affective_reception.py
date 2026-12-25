"""Shared N1 affect and listener encoder.

The base emotion slots and learned transition retain their layout. A low-rank
residual can change the request without inventing an emotion. Its sister heads
read the same features together with the current, bounded attentional cue.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .affective_delta import BASE
from .affective_memory import REQUESTS, AffectiveMemory, W
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector
from .timeline import batch_text

NAME = "n1_affective_reception"
CUES = ("empty", "statement", "speed", "detail", "held_speed", "held_detail", "busy")
EVENTS = (
    "pass",
    "agree",
    "disagree",
    "cede",
    "drop_speed",
    "drop_detail",
    "readback",
    "return",
    "listen",
    "advice",
)
NEXT = (
    "pass",
    "accept",
    "repair",
    "resume_speed",
    "resume_detail",
    "end_speed",
    "end_detail",
    "recall_speed",
    "recall_detail",
    "self_speed",
    "self_detail",
    "listen",
    "advice",
)
STYLE = ("plain", "cat")
REPLY = (
    (
        "accept",
        "repair",
        "end_speed",
        "end_detail",
        "self_speed",
        "self_detail",
        "resume_speed",
        "resume_detail",
    ),
    STYLE,
    VARIANTS,
)
FORMAT = (CUES, EVENTS, NEXT, REPLY, REQUESTS)


@dataclass(frozen=True)
class Decision:
    event: str
    act: str
    confidence: float


class Reception(AffectiveMemory):
    """The compact adaptation consumes only the current event, like encode()."""

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.fine = nn.Sequential(nn.Linear(W, 48), nn.SiLU())
        self.stack = nn.ModuleList(nn.Conv1d(48, 48, 3, padding=d, dilation=d) for d in (1, 2, 1))
        self.attend = nn.Conv1d(48, 5, 1)
        self.compact = nn.Sequential(nn.Linear(48 * 6 + 240, 168), nn.SiLU(), nn.Dropout(0.06))
        self.read_event = nn.Linear(168, len(EVENTS))
        self.policy = nn.Sequential(
            nn.Linear(168 + len(EVENTS) + len(CUES), 128), nn.SiLU(), nn.Linear(128, len(NEXT))
        )
        self.support = nn.Linear(168, 3)
        # The residual has only two nonzero coordinates. Preserve the
        # distribution of the remaining requests on ambiguous observations.
        channels = torch.tensor([REQUESTS.index("listen"), REQUESTS.index("advice")])
        self.register_buffer("modes", F.one_hot(channels, len(REQUESTS)).float())
        self.dropout = nn.Dropout(0.07)
        self.speaker = None

    @classmethod
    def warm(cls):
        m = cls()
        base = AffectiveMemory.load(BASE, voice=False)
        miss = m.load_state_dict(base.state_dict(), strict=False)
        if miss.unexpected_keys or any(
            k.startswith(("stages.", "tok.", "learn.", "act.", "revise.")) for k in miss.missing_keys
        ):
            raise ValueError("changed memory")
        m.empty_age = base.empty_age
        return m.eval()

    def finetune(self):
        self.eval()
        for block in (self.compact, self.policy, self.dropout):
            block.train()
        return self

    def sense(self, ids):
        valid = ids.ne(0).unsqueeze(-1)
        initial = self.norm(self.tok(ids)) * valid
        x = initial
        for layer in self.stages:
            x = layer(x, valid)
        weights = self.att(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        scene = self.reduce((weights @ x).flatten(1))
        observation = tuple(layer(scene) for layer in self.learn)

        mask = valid.transpose(1, 2)
        z = (self.fine(initial) * valid).transpose(1, 2)
        for layer in self.stack:
            z = (z + self.dropout(F.silu(layer(z)))) * mask
        att = self.attend(z).masked_fill(~mask, -1e4).softmax(-1)
        features = self.compact(torch.cat(((att @ z.transpose(1, 2)).flatten(1), z.amax(-1), scene), -1))
        event = self.read_event(features)
        support = self.support(features)
        request = observation[2] + (support.softmax(1)[:, 1:].pow(3) @ self.modes) * 30
        return (*observation[:2], request), event, features, support

    def encode(self, ids):
        return self.sense(ids)[0]

    def forward(self, ids, cues):
        values, event, features, support = self.sense(ids)
        act = self.policy(torch.cat((features, event.softmax(1) * 10, cues * 10), 1))
        return event, act, support, *values

    @torch.inference_mode()
    def decide(self, text, cue):
        if not text or len(text) > 94:
            return None
        ids = batch_text([text])[0]
        if ids.shape[-1] > 96:
            return None
        out = self(ids, vector([(cue,)], (CUES,)))
        (p, s), (q, t) = [z[0].softmax(0).max(0) for z in out[:2]]
        confidence = min(float(p), float(q))
        if confidence < 0.93 or not int(s) or int(t) < 1:
            return None
        return Decision(EVENTS[int(s)], NEXT[int(t)], confidence)

    @classmethod
    def trained(cls, affective, name=NAME):
        data = restore(name)
        if data["schema"] != FORMAT or data["base"] != BASE:
            raise ValueError("reception format")
        net = cls()
        net.load_state_dict(data["memory"])
        voice = Speller(REPLY, *data["dictionary"])
        voice.load_state_dict(data["speaker"])
        net.speaker = voice.eval()
        net.words = affective.base.words
        net.empty_age = affective.base.empty_age
        return net.eval()
