"""Learn when to think, act, send another message, or remain available in silence."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MOODS, ROLES, SIGNALS, TurnEncoder

EXTRA = ("plain", "thanks", "bye", "offer", "stories", "pause", "fix")
ACTS = SIGNALS + EXTRA[1:]
WORK = (
    "none",
    "probe",
    "charge",
    "try_start",
    "verify",
    "success_self",
    "success_other",
    "contradiction",
    "stuck",
)
SAY = (
    "quiet",
    "reply",
    "thanks",
    "bye",
    "repair",
    "clarify",
    "company",
    "share",
    "cat",
    "knight",
    "villain",
    "named",
    *(f"warm_{x}" for x in MOODS[1:]),
    *(f"step_{x}" for x in MOODS[1:]),
    "spark",
    "story",
    "twist",
    "clarify_task",
    "trial",
    "check",
    "next_test",
    "recall",
    "memory_question",
    *WORK[1:],
)
MODES = ("wait", "think", "act", "both")
PACE = ("rest", "soon", "normal", "later")
INPUTS = (ACTS, MOODS, ROLES, ("absent", "present"), WORK, MODES, ("closed", "open"))
OUTPUTS = (MODES, PACE, SAY)


class Openness(TurnEncoder):
    def __init__(self):
        super().__init__()
        self.label[-1] = nn.Linear(self.label[-1].in_features, len(EXTRA))
        self.name.requires_grad_(False)


@dataclass(frozen=True)
class Drive:
    hidden: torch.Tensor
    mode: torch.Tensor
    pace: torch.Tensor
    say: torch.Tensor
    mix: torch.Tensor


class Initiative(nn.Module):
    """Three readouts share recurrent context but have independent decisions."""

    def __init__(self, width=88):
        super().__init__()
        self.width = width
        self.observation = nn.Linear(sum(map(len, INPUTS)), width)
        self.dynamics = nn.GRU(width, width, batch_first=True)
        self.route = nn.Linear(width * 2, 3)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, width))
                for _ in range(3)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.readouts = nn.ModuleList([nn.Linear(width, len(v)) for v in OUTPUTS])

    def forward(self, ids, state=None):
        x = torch.cat(
            [
                v[:, :, None].eq(torch.arange(len(labels), device=ids.device)).float()
                for v, labels in zip(ids.unbind(2), INPUTS, strict=True)
            ],
            -1,
        )
        x = self.observation(x)
        if x.device.type == "privateuseone":
            g = self.dynamics
            h = x.new_zeros(x.size(0), self.width) if state is None else state[0]
            hidden = []
            for u in F.linear(x, g.weight_ih_l0, g.bias_ih_l0).unbind(1):
                ir, iz, inn = u.chunk(3, -1)
                hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
                z = (inn + (ir + hr).sigmoid() * hn).tanh()
                h = z + (iz + hz).sigmoid() * (h - z)
                hidden.append(h)
            output = torch.stack(hidden, 1)
            state = h[None]
        else:
            output, state = self.dynamics(x, state)
        joined = torch.cat([x, output], -1)
        weights = self.route(joined).softmax(-1)
        residual = torch.stack([m(joined) for m in self.experts], -2)
        z = self.norm(output + (weights[:, :, :, None] * residual).sum(-2))
        return Drive(state, *(head(z) for head in self.readouts), weights)


def features(signal, mood, role, present=False, work="none", mode="wait", available=True):
    labels = (
        signal,
        mood,
        role,
        "present" if present else "absent",
        work,
        mode,
        "open" if available else "closed",
    )
    return tuple(opts.index(value) for opts, value in zip(INPUTS, labels, strict=True))


def load_controller():
    from .concept_train import ROOT

    data = torch.load(ROOT / "adapters" / "n1_initiative.pt", map_location="cpu", weights_only=True)
    if data["inputs"] != INPUTS or data["outputs"] != OUTPUTS:
        raise ValueError("bad initiative interface")
    policy = Initiative()
    policy.load_state_dict(data["model"])
    return policy.eval()
