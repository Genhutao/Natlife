"""Neural realization of the selected intention. No idle timer or send policy."""

import torch
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .impulse import MOTIVES
from .neural_dialogue import restore
from .timeline import symbols

NAME = "n1_impulse_voice"


class Voice(DialogueVoice):
    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["styles"] != MOTIVES or ck["moods"] != MOODS:
            raise ValueError("changed impulse meanings")
        m = cls(ck["alphabet"], 144, styles=MOTIVES)
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def express(self, motive, mood, variant, topic=""):
        def one(k, n):
            return F.one_hot(torch.tensor([k]), n).float()

        entity = torch.zeros(1, MAX_NAME, dtype=torch.long)
        ids = list(symbols(topic))
        if ids and len(ids) <= MAX_NAME:
            entity[0, : len(ids)] = torch.tensor(ids)
        out, done = self.generate(
            one(MOTIVES.index(motive), len(MOTIVES)),
            torch.zeros(1, len(ROLES)),
            one(MOODS.index(mood), len(MOODS)),
            one(variant % VARIANTS, VARIANTS),
            entity,
            limit=56,
        )[0]
        return out if done else ""
