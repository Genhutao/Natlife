"""An implicit utterer is an action-grounded answer distinct from an explicit 'I'."""

import torch
from torch import nn
from torch.nn import functional as F

from .fact_model import LENGTH, OUTCOMES
from .neural_dialogue import restore
from .participant_model import FORMS as EXPLICIT
from .participant_model import ParticipantReader

FORMS = (*EXPLICIT, "implicit_peer")


class ExchangeReader(ParticipantReader):
    def __init__(self, d=64):
        super().__init__(d)
        self.reference[-1] = nn.Linear(2 * d, len(FORMS))

    def extra_loss(self, out, rows):
        goal = torch.tensor([FORMS.index(getattr(x, "answer_as", "plain")) for x in rows])
        return 0.73 * F.cross_entropy(out.form, goal, label_smoothing=0.015)


def load_exchange(name="n1_relay"):
    s = restore(name)
    if (s["length"], s["outcomes"], s["forms"]) != (LENGTH, OUTCOMES, FORMS):
        raise ValueError("wrong exchange model")
    m = ExchangeReader(s["d"])
    m.load_state_dict(s["model"])
    return m.eval()
