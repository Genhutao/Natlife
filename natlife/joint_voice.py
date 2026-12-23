"""Learned communication and repair with a pointer to the peer's name."""

import torch
from torch.nn import functional as F

from .dialogue_voice import MAX_NAME, MOODS, ROLES, VARIANTS, DialogueVoice
from .joint_turn import PERSONAL
from .neural_dialogue import restore

NAME = "n1_joint_voice"
TOPICS = (
    "talk",
    "read",
    "senses",
    "learning",
    "companion",
    "names",
    "memory",
    "persona",
    "feelings",
    "request",
    "reason",
    "copy",
    "roles",
    "meal",
    "plan",
    "affection",
    "story",
    "correction",
    "presence",
)
ACTS = (
    *PERSONAL,
    "interest",
    "peer",
    "interest_known",
    "peer_known",
    "yes",
    "no",
    "yes_learn",
    "unsure",
    "unknown",
    "reject_guess",
    "offer",
    "pause_guess",
    "misheard",
    "summary",
    "newer",
    "listen",
    "sensitive",
    "shared",
    "companion",
    "positive",
    "why_speak",
    "why_read",
    "why_learn",
    "why_sense",
    "why_feel",
    "why_join",
    "why_memory",
    "why_typo",
    "why_aware",
    *("topic_" + t for t in TOPICS),
)


class JointVoice(DialogueVoice):
    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != (ACTS, ROLES, VARIANTS, MAX_NAME):
            raise ValueError("changed communication inventory")
        net = cls(ck["alphabet"], ck["width"], styles=ACTS)
        net.load_state_dict(ck["model"])
        net.voiced = ck["voiced"]
        return net.eval()

    @torch.inference_mode()
    def say(self, angle, variant, role="none", entity=None):
        def one(i, n):
            return F.one_hot(torch.tensor([i]), n).float()

        if (angle, role) not in self.voiced:
            role = "none"
        if entity is None:
            entity = torch.zeros((1, MAX_NAME), dtype=torch.long)
        line, done = self.generate(
            one(ACTS.index(angle), len(ACTS)),
            one(ROLES.index(role), len(ROLES)),
            one(0, len(MOODS)),
            one(variant % VARIANTS, VARIANTS),
            entity,
            limit=72,
        )[0]
        return line if done else ""
