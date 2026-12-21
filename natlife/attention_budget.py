"""One shared, set-equivariant policy for selecting a read-only mental action.

The speech controller is independent. Novelty, unresolved cues and estimated
evidence availability compete with effort and attention to live interaction.
A null action is always available. Inputs contain no text or source IDs.
"""

import torch
from torch import nn

INPUTS = (
    "cue",
    "importance",
    "open",
    "conflict",
    "fresh",
    "evidence",
    "depth",
    "effort",
    "in_flight",
    "salience",
    "related",
)
KINDS = (
    "association",
    "verification",
    "counterfactual",
    "emotion",
    "agenda",
    "physical",
    "focus",
    "forecast",
)


class AttentionBudget(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(len(INPUTS), 48), nn.SiLU(), nn.Linear(48, 40), nn.SiLU())
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 2)) for _ in range(3)]
        )
        self.routes = nn.Linear(40, 3)

    def forward(self, x):
        z = self.encode(x)
        mix = self.routes(z).softmax(-1)
        heads = torch.stack([m(z) for m in self.experts], -2)
        values = (mix.unsqueeze(-1) * heads).sum(-2)
        return values[..., 0], values[..., 1], mix

    @classmethod
    def load(cls, name="n1_attention_budget"):
        from .neural_dialogue import restore

        meta = restore(name)
        if meta["inputs"] != INPUTS:
            raise ValueError("incompatible attention state")
        model = cls()
        model.load_state_dict(meta["model"])
        return model.eval()

    def decide(self, rows):
        gain, join, mix = self(torch.tensor(rows, dtype=torch.float32))
        ix = int(gain.argmax())
        return (
            ix if float(gain[ix]) > 0 else None,
            float(gain[ix]),
            float(join[ix].sigmoid()),
            int(mix[ix].argmax()),
        )
