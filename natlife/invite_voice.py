"""A learned short utterance conditional on a voluntarily handed-over floor."""

import torch
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .neural_dialogue import restore

NAME = "n1_invite_contact"
MEANINGS = (
    "chat",
    "bond",
    "empathy",
    "delight",
    "fresh",
    "on",
    "muted",
    "thinking",
    "withhold",
    "withdraw",
    "unsure",
    "check",
    "difficulty",
    "solitude",
)


class Tell(DialogueVoice):
    @classmethod
    def load(cls):
        data = restore(NAME)
        if data["meanings"] != MEANINGS:
            raise ValueError("invitation meanings")
        m = cls(data["alphabet"], 128, styles=MEANINGS)
        m.load_state_dict(data["model"])
        return m.eval()

    @torch.inference_mode()
    def alternatives(self, angle, mood, variant):
        def one(i, n):
            return F.one_hot(torch.tensor([i] * VARIANTS), n).float()

        k = torch.arange(VARIANTS)
        rows = self.generate(
            one(MEANINGS.index(angle), len(MEANINGS)),
            torch.zeros(VARIANTS, len(ROLES)),
            one(MOODS.index(mood), len(MOODS)),
            F.one_hot((k + variant) % VARIANTS, VARIANTS).float(),
            torch.zeros(VARIANTS, MAX_NAME, dtype=torch.long),
            limit=58,
        )
        return [text for text, done in rows if done and text]
