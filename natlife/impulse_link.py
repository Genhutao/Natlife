"""Conditional two-span pointer for an association across two witnessed episodes."""

import torch
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .neural_dialogue import restore
from .timeline import symbols

NAME = "n1_impulse_link"
PAIRS = ("food", "activity", "place")


class LinkVoice(DialogueVoice):
    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["pairs"] != PAIRS:
            raise ValueError("unexpected joint topics")
        m = cls(ck["alphabet"], 144, styles=PAIRS)
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def express(self, field, old, new, variant):
        if field not in PAIRS or not old or not new or old == new:
            return ""
        a, b = list(symbols(old)), list(symbols(new))
        if len(a) + len(b) > MAX_NAME:
            return ""
        entity = torch.zeros(1, MAX_NAME, dtype=torch.long)
        entity[0, : len(a) + len(b)] = torch.tensor(a + b)

        def one(index, n):
            return F.one_hot(torch.tensor([index]), n).float()

        text, done = self.generate(
            one(PAIRS.index(field), len(PAIRS)),
            torch.zeros(1, len(ROLES)),
            one(len(a) - 1, len(MOODS)),
            one(variant % VARIANTS, VARIANTS),
            entity,
            limit=61,
        )[0]
        if not done or any("「" + s + "」" not in text for s in (old, new)):
            return ""
        return text
