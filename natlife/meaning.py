"""Extend the same joint semantic encoder and conversational transition with new meanings."""

import torch

from .framing import SUBJECTS, Framing
from .response_form import HISTORY, LABELS, ResponseForm

CONCEPTS = ("human", "language", "feeling", "memory", "learning", "animal", "self_model")
DIRECTION = ("teach_me", "teach_you", "accept_example", "instant_learning")
EXTRA = DIRECTION + CONCEPTS + ("pace", "recovery", "pace_reason")
DETAILS = (
    "learn_scope",
    "teach_scope",
    "learn_demo",
    "short_no",
    "explain_pace",
    "recovery_ack",
) + tuple("example_" + v for v in CONCEPTS)


class Meaning(Framing):
    subjects = SUBJECTS + EXTRA

    @classmethod
    def warm(cls):
        model = cls()
        net = Framing.load("n1_redirect")
        with torch.no_grad():
            for name, p in model.state_dict().items():
                old = net.state_dict()[name]
                if name.startswith("head."):
                    p[: len(SUBJECTS)].copy_(old[: len(SUBJECTS)])
                    p[len(cls.subjects) :].copy_(old[len(SUBJECTS) :])
                else:
                    p.copy_(old)
        return model


class ExchangeForm(ResponseForm):
    subjects = Meaning.subjects
    history = HISTORY + EXTRA
    labels = (LABELS[0] + EXTRA + DETAILS, *LABELS[1:])
