"""Predict what a speaker is referring to and how the utterance should transform a response."""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .orientation import REFERENTS, Topic
from .preference_model import KINDS, Preference
from .timeline import batch_text

PERFORM = ("enact_love", "enact_joy", "enact_sad", "enact_anger", "enact_fear", "enact_miss")
FORMS = (
    "plain",
    "rewrite",
    "explain",
    "challenge",
    "short",
    "why",
    "demonstrate",
    "continue",
    "casting",
    "quoted",
    "exit",
)
SUBJECTS = KINDS + PERFORM


@dataclass(frozen=True)
class Frame(Topic):
    form: str
    certainty: float


class Framing(Preference):
    subjects = SUBJECTS

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(self.head.in_features, len(self.subjects) + len(FORMS))

    def forward(self, ids, lengths):
        joint, ref, aux = super().forward(ids, lengths)
        meaning, form = joint.split((len(self.subjects), len(FORMS)), 1)
        return meaning, ref, form, aux

    @classmethod
    def warm(cls):
        net = cls()
        old = Preference.load("n1_predicate").state_dict()
        with torch.no_grad():
            for name, param in net.state_dict().items():
                if name.startswith("head."):
                    param[: len(KINDS)].copy_(old[name])
                else:
                    param.copy_(old[name])
        return net

    @classmethod
    def load(cls, name="n1_framing"):
        ck = restore(name)
        if ck["labels"] != (cls.subjects, REFERENTS, FORMS):
            raise ValueError("incompatible interpretation vocabulary")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def read(self, texts):
        a, b, c, _ = self(*batch_text(texts))
        p, q = a.softmax(-1).max(-1)
        u, v = b.softmax(-1).max(-1)
        s, t = c.softmax(-1).max(-1)
        return [
            Frame(self.subjects[int(j)], float(i), REFERENTS[int(k)], float(l), FORMS[int(h)], float(g))
            for i, j, k, l, g, h in zip(p, q, v, u, s, t, strict=True)
        ]
