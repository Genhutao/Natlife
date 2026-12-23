"""A trainable extension of the N1 affect reader for temporal questions."""

from torch import nn

from .affective_memory import AffectiveMemory

BASE = "n1_affective_v2"
NAME = "n1_affective_temporal"
REQUEST = (
    "base",
    "report",
    "invite",
    "delta",
    "present_self",
    "present_peer",
    "prior_self",
    "prior_peer",
)


class DeltaReader(AffectiveMemory):
    def __init__(self):
        super().__init__()
        self.relation = nn.Linear(self.reduce[0].out_features, len(REQUEST))
        self.bounds = nn.Linear(self.tok.embedding_dim, 2)

    def features(self, ids):
        live = (ids > 0).unsqueeze(-1)
        x = self.norm(self.tok(ids)) * live
        for block in self.stages:
            x = block(x, live)
        att = self.att(x).masked_fill(~live, -1e4).transpose(1, 2).softmax(-1)
        pooled = self.reduce((att @ x).flatten(1))
        span = self.bounds(x).masked_fill(~live, -1e4).transpose(1, 2)
        return tuple(h(pooled) for h in self.learn) + (self.relation(pooled), *span.unbind(1))

    @classmethod
    def trainable(cls):
        model = cls()
        base = AffectiveMemory.load(BASE, voice=False)
        keys = model.load_state_dict(base.state_dict(), strict=False)
        if (
            set(keys.missing_keys)
            != {"relation.bias", "relation.weight", "bounds.weight", "bounds.bias"}
            or keys.unexpected_keys
        ):
            raise ValueError("mismatched state layout")
        for module in (model.revise, model.act):
            module.requires_grad_(False)
        return model
