"""Learn distinctions between an object, a speech act, and a request for its cause."""

import torch

from .meaning import ExchangeForm, Meaning

INTENTIONS = ("idea_love", "affinity_why", "turn_page", "concern", "mutual")
FOLLOW = ("example_love", "clarify_love", "respond_concern")


class Discourse(Meaning):
    subjects = Meaning.subjects + INTENTIONS

    @classmethod
    def warm(cls):
        net = cls()
        start = Meaning.load("n1_meaning").state_dict()
        n = len(Meaning.subjects)
        with torch.no_grad():
            for key, p in net.state_dict().items():
                old = start[key]
                if key.startswith("head."):
                    p[:n].copy_(old[:n])
                    p[len(cls.subjects) :].copy_(old[n:])
                else:
                    p.copy_(old)
        return net


class DiscourseForm(ExchangeForm):
    subjects = Discourse.subjects
    history = ExchangeForm.history + INTENTIONS
    labels = (ExchangeForm.labels[0] + INTENTIONS + FOLLOW, *ExchangeForm.labels[1:])
