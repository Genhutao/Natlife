"""Learn to address temporal fast weights from tokenized turns. No text matching at inference."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .concept_model import ConceptNatlife


@dataclass
class Event:
    slot: torch.Tensor
    age: torch.Tensor
    cue: torch.Tensor
    item: torch.Tensor
    flags: torch.Tensor
    spans: torch.Tensor


class EpisodeEncoder(ConceptNatlife):
    def __init__(self, config):
        super().__init__(config, log_age=True, lexical=True, adaptive=True)
        self.span = nn.Linear(config.d_model, 1)
        self.when = nn.Linear(config.d_model, 36)
        self.quality = nn.Linear(config.d_model, 3)

    def event(self, ids, lengths):
        state, h, _, x = self.encode(ids[:, None], lengths[:, None], return_hidden=True)
        spans = self.span(x[:, 0]).squeeze(-1)
        mask = torch.arange(ids.size(1), device=ids.device)[None] >= lengths[:, None]
        spans = spans.masked_fill(mask, -100)
        # Select at most four predicted subwords in utterance order.
        padded = F.pad(spans, (0, 4), value=-100)
        index = padded.topk(4).indices
        index = index.masked_fill(padded.gather(1, index) <= 0, ids.size(1)).sort(1).values
        pieces = F.pad(ids, (0, 1)).gather(1, index)
        item = F.normalize(self.tok_emb(pieces), dim=-1) * (index < ids.size(1))[..., None]
        last = h[:, 0]
        when = self.when(last)
        return Event(
            when[:, :3],
            when[:, 3:],
            F.normalize(state.key[:, 0], dim=-1),
            item.flatten(1),
            self.quality(last),
            spans,
        )
