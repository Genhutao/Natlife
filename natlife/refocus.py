"""Change the starting cue after an unsuccessful associative read.

A probe exposes a small set of event traces, including other attributes
bound to these events. The controller sees their similarities, never the
surface forms, answer IDs, unvisited traces or outcome of a future probe.
"""

from dataclasses import dataclass

import torch
from torch import nn

NAME = "n1_refocus"
ACTIONS = ("probe", "answer", "missing", "ambiguous")


class Refocus(nn.Module):
    """Permutation-equivariant in both memory rows and current cue positions."""

    def __init__(self, width=32):
        super().__init__()

        def head(n, m):
            return nn.Sequential(
                nn.Linear(n, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, m)
            )

        self.fit = head(7, 1)
        self.route = head(6, 1)
        self.action = head(8, len(ACTIONS))

    def forward(self, cues, prior, tried, sim, available, visible):
        """B x C cues, B x N x C similarities. N includes two padded slots if necessary."""
        active = cues.float()
        remaining = cues & ~tried
        count = active.sum(-1).clamp_min(1)
        # Unknown attributes have near-zero similarity. Opposing attributes
        # have negative similarity. An unprobed row never affects a reduction.
        observed = torch.where(visible[:, :, None] & cues[:, None, :], sim, torch.zeros_like(sim))
        pos = observed.clamp_min(0)
        neg = (-observed).clamp_min(0)
        known = pos + neg
        quality = torch.where(visible, available, torch.zeros_like(available))
        row = torch.stack(
            (
                quality,
                pos.sum(-1),
                neg.sum(-1),
                neg.amax(-1),
                count[:, None] - known.sum(-1),
                pos.sum(-1) / count[:, None],
                known.sum(-1) / count[:, None],
            ),
            -1,
        )
        logits = self.fit(row).squeeze(-1).masked_fill(~visible, -1e4)
        confidence = logits.sigmoid()
        # Include fixed null slots so that even an empty search has well-defined leaders.
        top = torch.cat((confidence, confidence.new_zeros(len(confidence), 2)), 1).topk(2, 1).values
        left = remaining.float().sum(-1)
        tried_n = (tried & cues).float().sum(-1)
        stats = torch.stack(
            (
                top[:, 0],
                top[:, 1],
                top[:, 0] - top[:, 1],
                left.clamp_max(1),
                (left / count),
                tried_n / count,
                visible.float().sum(-1).clamp_max(4) / 4,
                count / 6,
            ),
            -1,
        )
        supported = (pos * confidence[:, :, None]).amax(1)
        recent = neg.amax(1)
        route = self.route(
            torch.stack(
                (
                    prior,
                    supported,
                    recent,
                    pos.amax(1),
                    (tried_n / count)[:, None].expand_as(prior),
                    prior * recent,
                ),
                -1,
            )
        ).squeeze(-1)
        return self.action(stats), route.masked_fill(~remaining, -1e4), logits

    @classmethod
    def load(cls, name=NAME):
        from .neural_dialogue import restore

        d = restore(name)
        if d["actions"] != ACTIONS:
            raise ValueError("unknown association actions")
        net = cls()
        net.load_state_dict(d["model"])
        return net.eval()


@dataclass(frozen=True)
class Decision:
    action: str
    cue: int | None
    row: int | None
    certainty: float


@torch.inference_mode()
def decide(net, cues, prior, tried, sim, available, visible):
    action, route, fit = net(*(v.unsqueeze(0) for v in (cues, prior, tried, sim, available, visible)))
    p, k = action[0].softmax(-1).max(0)
    name = ACTIONS[int(k)]
    if name == "probe":
        if not (cues & ~tried).any():
            return Decision("missing", None, None, 0.0)
        return Decision(name, int(route[0].argmax()), None, float(p))
    if name == "answer":
        if not visible.any():
            return Decision("missing", None, None, 0.0)
        return Decision(name, None, int(fit[0].argmax()), min(float(p), float(fit.max().sigmoid())))
    return Decision(name, None, None, float(p))
