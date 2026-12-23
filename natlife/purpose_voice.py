"""Realize distinct epistemic acts; recalled operands may only fill an explicit slot."""

from collections import Counter
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import ROLES
from .neural_dialogue import restore
from .purpose import MOTIVES

NAME = "n1_purpose_voice"
SLOTS = dict(
    speak="",
    read="",
    ask="E",
    guess="EV",
    uncertain="E",
    confirm="V",
    refute="V",
    replace="NV",
    state="V",
    withdraw="",
    suppose="V",
    attribute="V",
    exclude="N",
    negative="N",
    denied="N",
    recall="EV",
    speculation="V",
    maybe="V",
    check="V",
    known="V",
    conflict="NV",
    missing="",
    used="",
    unchanged="NV",
    open="EN",
    provoked="E",
    pending="E",
    done="E",
)
PROFILES = ("math", "offered", "unresolved", "chosen", "copy", "note")
VARIANTS = 3
LABELS = MOTIVES[1:]


class Voice(nn.Module):
    def __init__(self, alphabet, width, phrase):
        super().__init__()
        self.alphabet = alphabet
        self.width = width
        self.phrase = phrase
        self.views = nn.Sequential(
            nn.Linear(len(ROLES) + len(SLOTS) + VARIANTS, 112),
            nn.SiLU(),
            nn.Linear(112, 136),
            nn.LayerNorm(136),
            nn.Linear(136, width * len(alphabet)),
        )
        self.motives = nn.Linear(len(LABELS), phrase * len(alphabet))
        self.hypothesis = nn.Linear(len(PROFILES) + VARIANTS, len(LABELS))

    def forward(self, view, labels, feature):
        x = torch.cat(
            [F.one_hot(v, n) for v, n in zip(view.T, (len(ROLES), len(SLOTS), VARIANTS))], 1
        ).float()
        h = torch.cat([F.one_hot(v, n) for v, n in zip(feature.T, (len(PROFILES), VARIANTS))], 1).float()
        return (
            self.views(x).reshape(-1, self.width, len(self.alphabet)),
            self.motives(F.one_hot(labels, len(LABELS)).float()).reshape(
                -1, self.phrase, len(self.alphabet)
            ),
            self.hypothesis(h),
        )

    @classmethod
    def load(cls, name=NAME):
        data = restore(name)
        if data["schema"] != (ROLES, SLOTS, LABELS, PROFILES, VARIANTS):
            raise ValueError("unrecognized voice")
        net = cls(data["alphabet"], data["width"], data["phrase"])
        net.load_state_dict(data["model"])
        return net.eval().cache()

    @staticmethod
    def inputs():
        return (
            torch.tensor(list(product(range(len(ROLES)), range(len(SLOTS)), range(VARIANTS)))),
            torch.arange(len(LABELS)),
            torch.tensor(list(product(range(len(PROFILES)), range(VARIANTS)))),
        )

    @torch.inference_mode()
    def cache(self):
        args = self.inputs()
        words, names, logits = self(*args)

        def decode(logit):
            return "".join(self.alphabet[j] for j in logit.argmax(-1).tolist()).partition(chr(0))[0]

        self.lines = {}
        for (i, j, k), row in zip(args[0].tolist(), words, strict=True):
            act = list(SLOTS)[j]
            s = decode(row)
            if not s or Counter(c for c in s if c in "ENV") != Counter(SLOTS[act]):
                raise ValueError("unbound purpose slot")
            self.lines[ROLES[i], act, k] = s
        self.terms = dict(zip(LABELS, map(decode, names), strict=True))
        self.guesses = {
            (PROFILES[i], v): tuple(LABELS[a] for a in ranks)
            for (i, v), ranks in zip(
                args[2].tolist(), logits.argsort(-1, descending=True).tolist(), strict=True
            )
        }
        return self

    def render(self, role, act, variant, **slots):
        if set(slots) != set(SLOTS[act]):
            raise ValueError("missing warrant")
        for key in ("V", "N"):
            if key in slots:
                slots[key] = self.terms[slots[key]]
        return "".join(slots.get(c, c) for c in self.lines[role, act, variant % VARIANTS])

    def guess(self, profile, variant, excluded):
        return next(
            (q for q in self.guesses[profile, variant % VARIANTS][:3] if q not in excluded), "none"
        )
