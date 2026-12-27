"""A fourth head for chronological reference in a single shared place encoder.

The score concerns the order of *reports*, not the chain depth of the
quoted speaker. Order and location are predicted without the ledger. The
ledger can then project matching evidence without guessing a speaker.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .neural_dialogue import restore
from .place_view import BOUND_SCHEMA, Lens, View
from .quantity_net import code

NAME = "n1_place_order"
ORDERS = ("ordinary", "first", "last", "all")
SCHEMA = (*BOUND_SCHEMA, ORDERS)


@dataclass(frozen=True)
class OrderedView(View):
    order: str = "ordinary"


class OrderedLens(Lens):
    def __init__(self):
        super().__init__()
        self.location_reader = True
        self.outputs = (*self.outputs, len(ORDERS))
        self.decide = nn.Linear(self.decide.in_features, sum(self.outputs))

    @classmethod
    def extend(cls, prior):
        if not prior.location_reader:
            raise ValueError("missing location spans")
        new = cls()
        params = new.state_dict()
        for k, v in prior.state_dict().items():
            dest = params[k]
            if k.startswith("decide."):
                dest = dest[: -len(ORDERS)]
            dest.copy_(v)
        return new

    @classmethod
    def load(cls, name=NAME):
        state = restore(name)
        if state["schema"] != SCHEMA:
            raise ValueError("incompatible report-order reader")
        model = cls()
        model.load_state_dict(state["model"])
        return model.eval()

    @torch.inference_mode()
    def read(self, texts):
        # Decoding remains identical to the parent on the old heads. The extra
        # output sits before the pointer. Only requests about sources use it.
        views = super().read(texts)
        active = [i for i, x in enumerate(views) if x is not None and x.act in ("nearest", "outer")]
        if not active:
            return views
        # Keep the inference path reentrant. The second pass is limited to
        # source questions and never caches mutable activations on the model.
        z = self(*code([texts[i] for i in active]))[-2].softmax(-1)
        for i, row in zip(active, z, strict=True):
            k = int(row.argmax())
            if k and row[k] >= 0.77:
                v = views[i]
                views[i] = OrderedView(
                    v.act, v.entity, v.person, min(v.confidence, float(row[k])), v.location, ORDERS[k]
                )
        return views
