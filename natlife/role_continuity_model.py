"""The N1 goal reader with additional intent classes and conditional speech."""

import torch
from torch import nn
from torch.nn import functional as F

from .role_goal_model import AFFECT, FIELDS, INTENT, OBSTACLE, Scene
from .role_goal_plan import VARIANTS
from .verbatim import encode

INTENTS = INTENT + ("if_deny", "if_grant", "redirect", "resume")
GROUPS = (INTENTS, OBSTACLE, AFFECT)
PRESENTATION = (("if_deny", "if_grant", "redirect", "progress"), VARIANTS)
SCHEMA = (*GROUPS, FIELDS, PRESENTATION)


class Reader(Scene):
    """Expand the old event readout without moving its object or emotion rows."""

    def __init__(self):
        super().__init__()
        self.intents = nn.Linear(self.intents.in_features, sum(map(len, GROUPS)))

    @classmethod
    def warm(cls, base):
        scene = Scene.load(base)
        weights = scene.state_dict()
        idx = [
            INTENT.index(k) if k in INTENT else INTENT.index(v)
            for k, v in zip(INTENTS, INTENT + ("deny", "grant", "alter", "line"), strict=True)
        ]
        idx += list(range(len(INTENT), scene.intents.out_features))
        for k in ("intents.weight", "intents.bias"):
            weights[k] = weights[k][idx]
        weights["intents.bias"][len(INTENT) : len(INTENTS)] -= 1.5
        model = cls()
        model.load_state_dict(weights)
        return model

    def forward(self, ids):
        # Same feature and pointer geometry as Scene.forward; the grouped
        # readout has four more rows and individual null addresses.
        valid = ids.ne(0).unsqueeze(-1)
        pos = valid.float().cumsum(1)
        n = valid.float().sum(1, keepdim=True).clamp_min(1)
        coords = torch.cat((pos / n, 1 - pos / n, pos.eq(1).float(), pos.eq(n).float()), -1)
        x = (self.norm(self.lookup(ids)) + self.offset(coords)) * valid.float()
        for layer in self.local:
            x = layer(x, valid.float())
        att = self.weight(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        event = self.event((att @ x).flatten(1))
        scores = self.intents(event).split(tuple(map(len, GROUPS)), -1)
        pointers = self.spans(F.gelu(self.binding(x) + self.question(event)[:, None]))
        pointers = pointers.masked_fill(~valid, -1e4)
        return (*scores, torch.cat((self.null(event)[:, None], pointers), 1).transpose(1, 2))

    @torch.inference_mode()
    def parse(self, texts):
        preds = tuple(scores.softmax(-1).max(-1) for scores in self(encode(texts)))
        rows = []
        for i, text in enumerate(texts):
            labels = [space[int(p.indices[i])] for space, p in zip(GROUPS, preds[:3], strict=True)]
            bounds = preds[-1].indices[i].tolist()
            used, slots = set(), []
            for start, end in zip(bounds[::2], bounds[1::2], strict=True):
                if start == end == 0:
                    slots.append("")
                elif 1 <= start <= end <= len(text) and used.isdisjoint(range(start, end + 1)):
                    used.update(range(start, end + 1))
                    slots.append(text[start - 1 : end])
                else:
                    break
            rows.append((*labels, tuple(slots), min(float(p.values[i].min()) for p in preds)))
        return rows


class GoalVoice(nn.Module):
    """Keep the original planner's copy arity checks and all ordinary heads."""

    def __init__(self, original, conditional):
        super().__init__()
        self.original = original
        self.conditional = conditional

    def spell(self, factors):
        act, _, variant = factors
        if act in PRESENTATION[0]:
            return self.conditional.spell((act, variant))
        return self.original.spell(factors)
