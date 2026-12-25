"""A role's voluntary continuation depends on an accepted scene and its age.

No raw sentences, phase index or scheduler tick number is a feature. An
episode in another role is never available. Time can change the inclination
to speak, but cannot supply a missing object or a previous action.
"""

from dataclasses import dataclass
from math import exp
from random import Random

import torch
from torch import nn

from .dialogue_state import ROLES
from .neural_dialogue import restore
from .role_goal_plan import Speller, vector

NAME = "n1_role_follow"
CAST = ROLES[1:]
EVENTS = (
    "none",
    "entry",
    "affection",
    "compliment",
    "contact",
    "play",
    "sound",
    "company",
    "sad",
    "joy",
    "meal",
    "thanks",
    "correction",
    "stop",
    "address",
    "attention",
)
CHOICES = ("quiet", "presence", "warmth", "delight", "curl", "play", "listen", "voice", "thanks")
VARIANTS = tuple(range(5))
VOICE = (CAST, CHOICES[1:], VARIANTS)
SENSE = (CAST, EVENTS, EVENTS)
# Emotional state and urgency dynamics are separate from what would be said.
BODY = (
    "warmth",
    "energy",
    "hesitation",
    "silence",
    "fade",
    "urge",
    "familiar",
    "spoke",
    "permission",
    "fresh",
)
SCHEMA = (SENSE, BODY, VOICE)
SCOPE = len(CAST) + len(EVENTS) * 2 + len(BODY)


@dataclass(frozen=True)
class Observation:
    role: str
    cue: str
    earlier: str
    warmth: float
    energy: float
    hesitation: float
    silence: float
    fade: float
    urge: float
    familiar: float
    spoke: float
    permission: float
    fresh: float


def batch(rows):
    keys = vector([(x.role, x.cue, x.earlier) for x in rows], SENSE)
    dense = torch.tensor([[getattr(x, k) for k in BODY] for x in rows], dtype=torch.float32)
    return torch.cat([keys, dense], 1)


class Volition(nn.Module):
    def __init__(self):
        super().__init__()
        self.link = nn.Sequential(nn.Linear(SCOPE, 92), nn.SiLU(), nn.Linear(92, 78), nn.SiLU())
        self.motive = nn.Linear(78, len(CHOICES))
        self.send = nn.Sequential(nn.Linear(78 + len(BODY), 48), nn.SiLU(), nn.Linear(48, 1))
        self.address = nn.Linear(78, 2)

    def forward(self, x):
        h = self.link(x)
        return self.motive(h), self.send(torch.cat((h, x[:, -len(BODY) :]), 1)), self.address(h)


@dataclass(frozen=True)
class Decision:
    motive: str
    readiness: float
    linked: bool
    confidence: float


class Follow:
    def __init__(self, net, voice):
        self.net, self.voice = net, voice

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("role schema")
        net = Volition()
        net.load_state_dict(ck["policy"])
        voice = Speller(VOICE, *ck["dictionary"])
        voice.load_state_dict(ck["voice"])
        return cls(net.eval(), voice.eval())

    @torch.inference_mode()
    def decide(self, s):
        act, p, old = self.net(batch([s]))
        q = act[0].softmax(-1).max(0)
        return Decision(
            CHOICES[int(q.indices)], float(p[0, 0].sigmoid()), bool(old[0].argmax()), float(q.values)
        )

    @torch.inference_mode()
    def alternatives(self, role, motive):
        cfg = vector([(role, motive, v) for v in VARIANTS], VOICE)
        matrix = self.voice(cfg).argmax(-1).tolist()
        return tuple(
            "".join(self.voice.vocab[i] for i in row[: row.index(0)]) if 0 in row else ""
            for row in matrix
        )


def pick(net, s, decision, nonce, recent, novelty, spoken):
    """One draw per accepted scene. More background ticks do not buy retries."""
    r = Random(nonce)
    if (
        r.random() >= decision.readiness
        or decision.motive == "quiet"
        or decision.confidence < 0.88
        or not s.permission
        or s.spoke
        or not s.fresh
    ):
        return "", -1
    order = list(VARIANTS)
    r.shuffle(order)
    candidates = net.alternatives(s.role, decision.motive)
    for k in order:
        if (decision.motive, k) in recent or not candidates[k]:
            continue
        if novelty is not None and spoken and not novelty.select([candidates[k]], spoken):
            continue
        return candidates[k], k
    return "", -1


def intensity(seconds):
    return 1 - exp(-max(0, seconds) / 17.0)
