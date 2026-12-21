"""An answer can be a quoted phrase or refer to one of the participants in this dialogue."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .anchor_model import AnchorReader, BoundRead
from .fact_model import LENGTH, OUTCOMES
from .neural_dialogue import restore

FORMS = ("plain", "copy", "peer", "self", "missing")
SURFACES = (None, None, "你", "我", None)


@dataclass(frozen=True)
class ParticipantRead(BoundRead):
    form: torch.Tensor


class ParticipantReader(AnchorReader):
    def __init__(self, d=64):
        super().__init__(d)
        self.reference = nn.Sequential(
            nn.Linear(3 * d, 2 * d), nn.LayerNorm(2 * d), nn.SiLU(), nn.Linear(2 * d, len(FORMS))
        )
        self.subject_pool = nn.Linear(d, 2)

    def read(self, m, q, lag, *, ablate=""):
        result = super().read(m, q, lag, ablate=ablate)
        chosen = result.start[:, :1].softmax(-1) @ m.key.flatten(1, 2)
        att = (
            self.subject_pool(q.key).masked_fill(~q.valid[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        )
        context = att @ q.key
        if ablate == "concept":
            context = context * 0
        text = self.reference(torch.cat((chosen, context), dim=1).flatten(1))
        return ParticipantRead(**vars(result), form=text)

    def extra_loss(self, out, rows):
        goal = torch.tensor([FORMS.index(getattr(x, "answer_as", "plain")) for x in rows])
        return 0.68 * F.cross_entropy(out.form, goal, label_smoothing=0.018)


def load_participant(name="n1_participant"):
    state = restore(name)
    if state["length"] != LENGTH or state["outcomes"] != OUTCOMES or state["forms"] != FORMS:
        raise ValueError("wrong checkpoint")
    model = ParticipantReader(state["d"])
    model.load_state_dict(state["model"])
    return model.eval()
