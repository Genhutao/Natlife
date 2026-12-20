"""A causal sensor policy with a short recurrent focus and six independently queried traces."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .action_world import ACTIONS, INPUTS, MOODS

OUTPUTS = {
    "owner": ("none", "self", "other", "unknown"),
    "status": ("none", "planned", "unknown", "success", "failure", "conflict"),
    "mood": MOODS,
    "mode": ("wait", "think", "act", "both"),
    "action": ACTIONS,
    "focus": INPUTS["object"],
}
H = len(OUTPUTS)


@dataclass(frozen=True)
class Transition:
    answers: tuple[torch.Tensor, ...]
    evidence: torch.Tensor
    mix: torch.Tensor
    features: torch.Tensor

    def choices(self):
        return torch.stack([a.argmax(-1) for a in self.answers], -1)


class Agency(nn.Module):
    """Observations in, choices and causal evidence distributions out. No simulator access."""

    def __init__(self, width=96, d=16, experts=3):
        super().__init__()
        self.width = width
        self.d = d
        self.embed = nn.Linear(sum(len(v) for v in INPUTS.values()), width)
        self.focus = nn.GRU(width, width, batch_first=True)
        self.context = nn.Linear(width * 2, width)
        self.queries = nn.Linear(width, H * d)
        self.keys = nn.Linear(width, H * d)
        self.null = nn.Linear(width, H)
        self.value = nn.Linear(width, d)
        self.lag = nn.Parameter(torch.full((H,), 0.3))
        self.read = nn.Linear(width + H * d, width)
        self.route = nn.Linear(width, experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
                for _ in range(experts)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.heads = nn.ModuleList([nn.Linear(width, len(names)) for names in OUTPUTS.values()])

    def represent(self, ids):
        # Index comparison also works on devices with no scatter-based one-hot kernel.
        return torch.cat(
            [
                v[:, :, None].eq(torch.arange(len(labels), device=ids.device)).to(self.lag.dtype)
                for v, labels in zip(ids.unbind(2), INPUTS.values(), strict=True)
            ],
            -1,
        )

    def run_focus(self, x):
        if x.device.type != "privateuseone":
            return self.focus(x)[0]
        g = self.focus
        h = x.new_zeros(x.size(0), self.width)
        values = []
        for u in F.linear(x, g.weight_ih_l0, g.bias_ih_l0).unbind(1):
            ir, iz, inn = u.chunk(3, -1)
            hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, -1)
            new = (inn + (ir + hr).sigmoid() * hn).tanh()
            h = new + (iz + hz).sigmoid() * (h - new)
            values.append(h)
        return torch.stack(values, 1)

    def forward(self, ids, ablate="", calibration=None):
        if ablate not in ("", "focus", "concept", "both", "affect", "single"):
            raise ValueError("unknown ablation")
        b, t, _ = ids.shape
        if ablate == "affect":
            fields = list(ids.unbind(2))
            fields[list(INPUTS).index("mood")] = torch.zeros_like(fields[0])
            ids = torch.stack(fields, -1)
        features = self.represent(ids)
        if calibration is not None:
            features = calibration(ids, features)
        x = self.embed(features)
        hidden = torch.zeros_like(x) if ablate in ("focus", "both") else self.run_focus(x)
        context = F.silu(self.context(torch.cat([x, hidden], -1)))

        def heads(z):
            return z.reshape(b, t, H, self.d).transpose(1, 2)

        score = (heads(self.queries(context)) @ heads(self.keys(context)).transpose(2, 3)) * (
            self.d**-0.5
        )
        positions = torch.arange(t, device=x.device, dtype=x.dtype)
        lag = positions[:, None] - positions[None, :]
        score = score - self.lag[None, :, None, None] * lag[None, None]
        score = score.masked_fill(lag[None, None] < 0, -10000.0)
        # Candidate zero is the learned null pointer. Actual source i occupies slot i+1.
        score = torch.cat([self.null(context).transpose(1, 2).unsqueeze(-1), score], -1)
        values = self.value(context)[:, None].expand(b, H, t, self.d)
        trace = (score.softmax(-1)[:, :, :, 1:] @ values).transpose(1, 2).reshape(b, t, -1)
        if ablate in ("concept", "both"):
            trace = torch.zeros_like(trace)
        read = F.silu(self.read(torch.cat([context, trace], -1)))
        mix = self.route(read).softmax(-1)
        if ablate == "single":
            mix = torch.ones_like(mix) / mix.size(-1)
        experts = torch.stack([m(read) for m in self.experts], -2)
        z = self.norm(read + (mix[:, :, :, None] * experts).sum(-2))
        return Transition(tuple(out(z) for out in self.heads), score.transpose(1, 2), mix, z)


def load_agency(name="n1_agency"):
    from .concept_train import ROOT

    meta = torch.load(ROOT / "adapters" / (name + ".pt"), map_location="cpu", weights_only=True)
    if meta["inputs"] != INPUTS or meta["outputs"] != OUTPUTS:
        raise ValueError("action interface mismatch")
    model = Agency()
    model.load_state_dict(meta["model"])
    return model.eval()
