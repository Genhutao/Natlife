"""Predict the intent and the endpoints of a cross-event memory read."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .timeline import FIELDS, PEER, WIDTH, TimelineN1, segment_indices


@dataclass(frozen=True)
class LinkFeatures:
    kind: torch.Tensor
    target: torch.Tensor
    key: torch.Tensor
    spans: torch.Tensor
    peer: torch.Tensor
    value: torch.Tensor

    def row(self, index):
        return LinkFeatures(*(x[index] for x in vars(self).values()))


class LinkMixture(nn.Module):
    """Blend span evidence from a discourse expert and a temporal specialist.

    The learned distribution over cross-event reads and follow-ups also gates
    the span and endpoint experts. Both encoders share frozen symbol vectors.
    """

    def __init__(self, discourse, specialist):
        super().__init__()
        if not torch.equal(discourse.tok_emb.weight, specialist.tok_emb.weight):
            raise ValueError("incompatible symbol basis")
        self.discourse = discourse
        self.specialist = specialist
        # Share both sides of the tied embedding instead of carrying two tables.
        self.specialist.tok_emb = self.discourse.tok_emb
        self.specialist.lm_head = self.discourse.lm_head

    @property
    def tok_emb(self):
        return self.discourse.tok_emb

    @property
    def attn_config(self):
        return self.discourse.attn_config

    def forward(self, ids, lengths):
        general, loss1 = self.discourse(ids, lengths)
        temporal, loss2 = self.specialist(ids, lengths)
        w = general.kind.softmax(1)[:, 1:4].sum(1, keepdim=True)

        def blend(field):
            a = getattr(general, field)
            b = getattr(temporal, field)
            weight = w if a.ndim == 2 else w[:, :, None]
            return a * (1 - weight) + b * weight

        spans = blend("spans")

        def copy(channel, n):
            pos = segment_indices(spans[:, :, channel], n)
            token = F.pad(ids, (0, 1)).gather(1, pos)
            return F.normalize(self.tok_emb(token), dim=-1) * (token != 0)[:, :, None].to(spans.dtype)

        return LinkFeatures(
            general.kind, blend("target"), blend("key"), spans, copy(1, PEER), copy(0, WIDTH)
        ), loss1 + loss2


class LinkEncoder(TimelineN1):
    def __init__(self, classes=4):
        super().__init__()
        width = 2 * self.config.d_model
        # The temporal weights and the query vectors must share a symbol basis.
        del self.time_head, self.quality
        self.endpoint = nn.Linear(width, FIELDS)
        self.kind = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, classes))

    def forward(self, ids, lengths):
        x, mask, aux = self.encode_context(ids, lengths)
        att = self.pooling(x).masked_fill(mask[:, :, None], -100).transpose(1, 2).softmax(-1)
        key, target, intent = (att @ x).unbind(1)
        spans = self.tag(x).masked_fill((ids < 8)[:, :, None], -100)

        def copy(channel, n):
            pos = segment_indices(spans[:, :, channel], n)
            token = F.pad(ids, (0, 1)).gather(1, pos)
            return F.normalize(self.tok_emb(token), dim=-1) * (token != 0)[:, :, None].to(x.dtype)

        return LinkFeatures(
            self.kind(intent),
            self.endpoint(target),
            self.address(key),
            spans,
            copy(1, PEER),
            copy(0, WIDTH),
        ), aux
