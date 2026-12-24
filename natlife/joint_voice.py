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


CHOICE_ACTS = ACTS + ("obliged", "discretion", "physical", "why_choice", "why_physical", "optional")


OUTCOME_ACTS = CHOICE_ACTS + (
    "request_meaning",
    "request_hold",
    "request_optional",
    "request_offer",
    "request_positive",
    "choice_done",
    "choice_hold",
    "choice_play",
    "choice_declined",
    "choice_offer",
    "choice_failed",
)
DIRECTION_ACTS = OUTCOME_ACTS + ("request_inverse",)


class JointVoice(DialogueVoice):
    def __init__(self, alphabet, width=144, *, styles=ACTS):
        super().__init__(alphabet, width, styles=styles)
        self.acts = styles

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] not in (
            (ACTS, ROLES, VARIANTS, MAX_NAME),
            (CHOICE_ACTS, ROLES, VARIANTS, MAX_NAME),
            (OUTCOME_ACTS, ROLES, VARIANTS, MAX_NAME),
            (DIRECTION_ACTS, ROLES, VARIANTS, MAX_NAME),
        ):
            raise ValueError("changed communication inventory")
        net = cls(ck["alphabet"], ck["width"], styles=ck["schema"][0])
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
            one(self.acts.index(angle), len(self.acts)),
            one(ROLES.index(role), len(ROLES)),
            one(0, len(MOODS)),
            one(variant % VARIANTS, VARIANTS),
            entity,
            limit=72,
        )[0]
        return line if done else ""
