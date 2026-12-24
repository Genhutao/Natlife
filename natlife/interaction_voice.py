"""A small conditional decoder for evaluations and questions about style."""

import torch
from torch.nn import functional as F

from .dialogue_voice import MAX_NAME, MOODS, ROLES, VARIANTS, DialogueVoice
from .neural_dialogue import restore

NAME = "n1_interaction_voice"
ACTS = (
    "play",
    "direct",
    "less_play",
    "less_direct",
    "only_play",
    "only_direct",
    "only_unknown",
    "unsure",
    "rollback",
    "replay",
    "redirect",
    "mismatch",
    "ambiguous",
    "usual_play",
    "usual_direct",
    "unclear",
    "temporary_conflict",
    "none",
)


class Acknowledge(DialogueVoice):
    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["schema"] != (ACTS, ROLES, VARIANTS):
            raise ValueError("incompatible feedback decoder")
        net = cls(d["alphabet"], d["width"], styles=ACTS)
        net.load_state_dict(d["model"])
        net.voiced = d["voiced"]
        return net.eval()

    @torch.inference_mode()
    def say(self, act, role, variant):
        def unit(k, size):
            return F.one_hot(torch.tensor([k]), size).float()

        if (act, role) not in self.voiced:
            role = "none"
        value, complete = self.generate(
            unit(ACTS.index(act), len(ACTS)),
            unit(ROLES.index(role), len(ROLES)),
            unit(0, len(MOODS)),
            unit(variant % VARIANTS, VARIANTS),
            torch.zeros(1, MAX_NAME, dtype=torch.long),
            limit=60,
        )[0]
        return value if complete else ""
