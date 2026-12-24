"""Decode a single most likely span on the alternative read only.

This read has no authority to change the stored weights. It runs only when
the primary evidence-backed recall has failed. The address encoder still
gets its field distribution from the alternative network, while a mixture
of incompatible boundaries no longer creates a blended object address.
"""

from dataclasses import replace

import torch
from torch import nn

from .native_metric import Learned


def choose(spans):
    # A point mass for each categorical endpoint, including its null index.
    # The standard bind() applies softmax, so these are log probabilities.
    return torch.full_like(spans, -torch.inf).scatter_(-1, spans.argmax(-1, keepdim=True), 0.0)


class Alternative(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.reader = net

    def forward(self, item):
        out = self.reader(item)
        return replace(out, spans=choose(out.spans))


def with_pointer(rt):
    result = Learned(rt, rt.metric)
    result.alternative = Alternative(rt.alternative).eval()
    return result
