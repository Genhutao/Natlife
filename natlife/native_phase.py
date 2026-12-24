"""Distributed, order-sensitive cues in a shared Adhara2 fast MLP.

Relative positions start at a soft boundary in the current input. The same
entity can have the same address in a different sentence. No dictionaries,
per-example keys, saved states or vocabulary heads are added to the runtime.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .native_trace import DIM, SEED, STEPS, Trace


class PhaseTrace(Trace):
    sources = ("native_phase.py", "native_phase_fit.py", "native_phase_data.py")

    def __init__(self, embedding, prior):
        super().__init__(embedding, prior)
        gen = torch.Generator().manual_seed(SEED + 317)
        # Isotropic offsets for byte fallback pieces and phase shifts for each
        # position. All are shared. No observed names determine these vectors.
        self.register_buffer("pieces", torch.randn((4, DIM), generator=gen), persistent=False)
        self.register_buffer("omega", torch.randn((2, DIM), generator=gen), persistent=False)
        self.register_buffer(
            "angles", torch.rand((STEPS, DIM), generator=gen) * 6.283185, persistent=False
        )
        self.sensitivity = nn.Parameter(torch.zeros(2, DIM))
        self.shift = nn.Parameter(torch.zeros(STEPS, 1))

    def bind(self, item, field, spans):
        p, q = (spans[:, :, :2] * 1.75).softmax(-1).unbind(3)
        membership = p.cumsum(-1) * q.flip(-1).cumsum(-1).flip(-1)
        pos = torch.arange(membership.size(-1), device=p.device, dtype=p.dtype)
        # Differentiable relative position. Character features keep track of
        # the order of byte pieces, e.g. among names sharing only a prefix.
        rel = pos - (p * pos).sum(-1, keepdim=True)
        chars = (self.vectors[item.parts] * self.pieces).sum(2)
        chars = F.normalize(chars, dim=-1) * DIM**0.5
        # Three moments use different projections to separate reversed names,
        # shared first/last characters and a missing second cue.
        coord = membership * (rel * 0.48).cos()
        first = membership * (rel * 0.81).sin()
        x = coord @ chars[:, None] + (first @ chars[:, None]).roll(173, -1)
        x = x + ((p - q) @ chars[:, None]).roll(77, -1) * 0.34
        occupied = 1 - p[..., :1]
        gain = 1.5 + 0.5 * self.sensitivity.tanh()
        args = x * gain + occupied * self.omega + p[..., :1] * self.empty
        code = args[:, :, 0] + args[:, :, 1].roll(139, -1)
        relation = (field * 1.65).softmax(-1) @ self.relations
        mixed = torch.sin(code + 2.2 * relation)
        return F.normalize(mixed * (1 + 0.35 * self.cue_gain.tanh()), dim=-1)

    def address(self, cue, steps):
        # Separate phases for each generated token. Unrelated facts cannot
        # acquire a coherent marker merely by sharing a relation or place.
        theta = cue[:, :, None] * DIM**0.5 * (1.8 + 0.30 * self.shift[steps][:, None])
        x = torch.sin(theta + self.angles[steps][:, None]) * self.phase[steps][:, None]
        return F.normalize(x - (x @ self.left).unsqueeze(-1) * self.left, dim=-1)
