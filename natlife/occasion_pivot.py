"""Learn whether the current utterance is about an episode, refers back to it, or is unrelated."""

import torch
from torch import nn
from torch.nn import functional as F

from .lexical_reader import lookup
from .neural_dialogue import restore
from .occasion_aspect import ASPECT
from .occasion_model import FIELDS, OccasionReader
from .timeline import batch_text

NAME = "n1_occasion_pivot"
ACTIONS = ("unrelated", "new", *FIELDS)


class Pivot(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.register_buffer("lexicon", seed.lexicon)
        self.register_buffer("features", seed.features)
        for name in ("tok", "norm", "lexical", "stages", "att", "reduce", "drop"):
            setattr(self, name, getattr(seed, name))
        self.head = nn.Linear(240, len(ACTIONS))

    def forward(self, ids, indices=None):
        if indices is None:
            indices = lookup(self.lexicon, ids)
        mask = ids.gt(0).unsqueeze(-1)
        gram = F.embedding(indices, self.features).flatten(2)
        x = self.norm(self.tok(ids) + self.lexical(self.drop(gram))) * mask
        for stage in self.stages:
            x = stage(x, mask)
        attention = self.att(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        return self.head(self.reduce((attention @ x).flatten(1)))

    @classmethod
    def load(cls):
        d = restore(NAME)
        if d["actions"] != ACTIONS:
            raise ValueError("incompatible pivot")
        net = cls(OccasionReader.load(ASPECT))
        net.load_state_dict(d["model"])
        return net.eval()

    @torch.inference_mode()
    def decide(self, text):
        if not text or len(text) > 94:
            return ("unrelated", 0.0)
        ids, n = batch_text([text])
        if int(n[0]) > 96:
            return ("unrelated", 0.0)
        p, k = self(ids)[0].softmax(-1).max(0)
        return ACTIONS[int(k)], float(p)
