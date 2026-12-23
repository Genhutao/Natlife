"""Generate a short follow-up conditioned on an observed action and reported intention."""

import torch
from torch.nn import functional as F

from .dialogue_state import MAX_NAME, MOODS, ROLES
from .dialogue_voice import VARIANTS, DialogueVoice
from .neural_dialogue import restore
from .timeline import symbols

NAME = "n1_action_voice"
ANGLES = (
    "curious",
    "copy",
    "math",
    "note",
    "unknown",
    "missing",
    "self_copy",
    "self_math",
    "self_note",
    "self_initiative",
    "guess_copy",
    "guess",
    "release",
    "retract",
    "deny_guess",
    "precision",
    "attention",
    "playful",
    "response",
    "unspecified",
    "meow",
    "bark",
    "play",
    "laugh",
    "meow_pending",
    "recall_precision",
    "recall_attention",
    "recall_playful",
    "recall_response",
    "recall_unspecified",
)


class ActionVoice(DialogueVoice):
    @classmethod
    def load(cls):
        ck = restore(NAME)
        if ck["styles"] != ANGLES or ck["moods"] != MOODS:
            raise ValueError("changed explanation meanings")
        m = cls(ck["alphabet"], 144, styles=ANGLES)
        m.load_state_dict(ck["model"])
        return m.eval()

    @torch.inference_mode()
    def express(self, angle, variant, topic=""):
        mood = "neutral"

        def one(k, n):
            return F.one_hot(torch.tensor([k]), n).float()

        entity = torch.zeros(1, MAX_NAME, dtype=torch.long)
        ids = list(symbols(topic))
        if ids and len(ids) <= MAX_NAME:
            entity[0, : len(ids)] = torch.tensor(ids)
        out, done = self.generate(
            one(ANGLES.index(angle), len(ANGLES)),
            torch.zeros(1, len(ROLES)),
            one(MOODS.index(mood), len(MOODS)),
            one(variant % VARIANTS, VARIANTS),
            entity,
            limit=56,
        )[0]
        return out if done else ""
