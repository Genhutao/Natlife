"""A short-lived motor and affect policy for the kitten scene.

Choose a kind of action before generating any text. Recent actions leave
decaying traces in the policy input. The user's feedback can change the
next move without being treated as a demand for a particular response.
"""

from dataclasses import dataclass
from math import exp

import torch
from torch import nn

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector

NAME = "n1_word_acting"
CONTACT = ("play", "gentle", "lively", "repair")
MOTION = (
    "answer",
    "tap",
    "inspect",
    "invite",
    "purr",
    "curl",
    "lean",
    "rub",
    "chase",
    "pounce",
    "dash",
    "hide",
)
VOCAB = (MOTION + ("adjust", "rephrase"), VARIANTS)
POSE = ("still", *MOTION)
# Warmth, arousal and reaction to a correction. No generated words.
FORMAT = (CONTACT, MOTION, POSE, VOCAB, 3)
WIDTH = len(CONTACT) + len(POSE) + 3 + len(MOTION)


@dataclass(frozen=True)
class Trace:
    motion: str
    state: tuple


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.settle = nn.Sequential(
            nn.Linear(len(CONTACT) + 3, 24), nn.Tanh(), nn.Linear(24, 3), nn.Tanh()
        )
        self.evaluate = nn.Sequential(
            nn.Linear(WIDTH, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, len(MOTION))
        )

    def forward(self, x):
        i = len(CONTACT)
        state = self.settle(x[:, : i + 3])
        q = self.evaluate(torch.cat((x[:, :i], state, x[:, i + 3 :]), -1))
        return state, q

    @torch.inference_mode()
    def choose(self, frame):
        s, q = self(frame)
        return Trace(MOTION[int(q[0].argmax())], tuple(round(float(t), 5) for t in s[0]))


def attend(rows, now, turn):
    # Turn and wall time both matter. No idle tick or question refreshes either.
    return tuple(
        r
        for r in rows
        if r.gesture and not r.revoked and 0 < turn - r.turn <= 6 and 0 <= now - r.created < 180
    )[-5:]


def features(cue, rows, now, turn):
    seen = [0.0] * len(MOTION)
    pose = "still"
    state = (0.0,) * 3
    for row in rows:
        g = row.gesture
        age = (turn - row.turn - 1) / 3.5 + (now - row.created) / 105
        d = exp(-age)
        if g.motion in MOTION:
            k = MOTION.index(g.motion)
            seen[k] = max(seen[k], d)
            pose = g.motion
        state = tuple(a * d for a in g.state)
    return torch.cat(
        (
            vector([(cue,)], (CONTACT,)),
            torch.tensor([state]),
            vector([(pose,)], (POSE,)),
            torch.tensor([seen]),
        ),
        1,
    )


class Actor:
    def __init__(self, policy, voice):
        self.policy = policy
        self.voice = voice

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["format"] != FORMAT:
            raise ValueError("acting format")
        net = Policy()
        voice = Speller(VOCAB, *d["dictionary"])
        net.load_state_dict(d["policy"])
        voice.load_state_dict(d["voice"])
        return cls(net.eval(), voice.eval())

    @torch.inference_mode()
    def perform(self, cue, cat, rows, now, turn, variant):
        focus = attend(rows, now, turn)
        played = self.policy.choose(features(cue, focus, now, turn))
        if cue == "repair":
            played = Trace("adjust" if cat else "rephrase", played.state)
        line = self.voice.spell((played.motion, VARIANTS[variant % len(VARIANTS)]))
        return played, line, tuple(r.turn for r in focus)
