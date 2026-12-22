"""N1 situation encoder plus a differentiable, variable-size concept address head.

Raw code points are processed once. The address matcher sees a predicted
relative reference and non-lexical similarity/topology observations. The null
row competes with live concepts and can win even in a full memory.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .quantity_net import WIDTH, Block

ACTIONS = (
    "pass",
    "plan",
    "limit",
    "add",
    "cancel",
    "lift",
    "revise",
    "ask_goal",
    "ask_limit",
    "ask_both",
)
ROUTES = ("focus", "first", "last", "other", "named", "second")
SLOTS = ("goal", "constraint")
MAX_RECORDS = 4
MAX_AGE = 12
MAX_INPUT = 94
MAX_SPAN = 36
TAGS = (
    "open",
    "focused",
    "first",
    "last",
    "other",
    "second",
    "exact",
    "shared",
    "overlap",
    "run",
    "bigram",
    "null",
)
SCHEMA = (ACTIONS, ROUTES, SLOTS, TAGS)


class SituationNet(nn.Module):
    """A single current-turn pass predicts an operation, focus and two character spans."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.position = nn.Linear(4, WIDTH)
        self.local = nn.ModuleList(Block(d) for d in (1, 2, 4, 8, 1))
        self.pool = nn.Linear(WIDTH, 5)
        self.state = nn.Sequential(
            nn.Linear(WIDTH * 5, 160), nn.SiLU(), nn.LayerNorm(160), nn.Dropout(0.075)
        )
        self.decision = nn.Linear(160, len(ACTIONS) + len(ROUTES))
        self.query = nn.Linear(160, WIDTH)
        self.token = nn.Linear(WIDTH, WIDTH)
        self.span = nn.Linear(WIDTH, len(SLOTS) * 2)
        self.null = nn.Linear(160, len(SLOTS) * 2)
        self.address = nn.Sequential(
            nn.Linear(len(ROUTES) + len(TAGS), 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    @classmethod
    def warm(cls):
        x = cls()
        with torch.no_grad():
            x.emb.weight.copy_(restore("n1_sprout_clues")["model"]["tok_emb.weight"])
        return x

    @classmethod
    def load(cls, name):
        if not name.startswith("n1_situational") or not name.replace("_", "").isalnum():
            raise ValueError("unexpected name")
        bundle = restore(name)
        if bundle["schema"] != SCHEMA:
            raise ValueError("incompatible task memory")
        x = cls()
        x.load_state_dict(bundle["model"])
        return x.eval()

    def forward(self, ids):
        valid = ids.ne(0)
        length = valid.float().sum(1, keepdim=True).clamp_min(1)
        rank = valid.float().cumsum(1)
        pos = torch.stack(
            (rank / length, (length - rank + 1) / length, rank.eq(1), rank.eq(length)), dim=-1
        )
        mask = valid.unsqueeze(-1)
        h = (self.norm(self.emb(ids)) + self.position(pos)) * mask
        for layer in self.local:
            h = layer(h, mask.float())
        att = self.pool(h).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        z = self.state((att @ h).flatten(1))
        op, ref = self.decision(z).split((len(ACTIONS), len(ROUTES)), -1)
        s = self.span(F.gelu(self.token(h) + self.query(z).unsqueeze(1))).masked_fill(~mask, -1e4)
        bounds = torch.cat((self.null(z).unsqueeze(1), s), 1).transpose(1, 2)
        return op, ref, bounds

    def score(self, routes, features):
        controls = routes.unsqueeze(1).expand(-1, features.size(1), -1)
        logits = self.address(torch.cat((features, controls), dim=-1)).squeeze(-1)
        # Padded rows do not exist in memory. The null candidate always does.
        return logits.masked_fill(features[..., 0].eq(0), -1e4)


def linked(a, b):
    """Identity, token overlap and longest common contiguous substring. No dictionary."""
    if not a or not b:
        return (0.0,) * 5
    i, j = set(a), set(b)
    x, y = set(zip(a, a[1:])), set(zip(b, b[1:]))
    best = 0
    row = [0] * (len(b) + 1)
    for c in a:
        row = [0] + [row[r] + 1 if c == t else 0 for r, t in enumerate(b)]
        best = max(best, max(row))
    return (
        float(a == b),
        len(i & j) / len(i),
        len(i & j) / len(i | j),
        best / len(a),
        len(x & y) / max(1, len(x)),
    )


def candidates(keys, focus, query):
    """Input keys are (creation id, goal) pairs. Row zero is 'no supported match'."""
    if len(keys) > MAX_RECORDS:
        raise ValueError("unbounded candidate input")
    rows = [[1.0] + [0.0] * (len(TAGS) - 2) + [1.0]]
    previous = max((i for i, _ in keys if i != focus), default=0)
    for ident, goal in keys:
        flags = [ident == focus, ident == 1, ident == keys[-1][0], ident == previous, ident == 2]
        rows.append([1.0, *map(float, flags), *linked(query, goal), 0.0])
    while len(rows) < MAX_RECORDS + 1:
        rows.append([0.0] * len(TAGS))
    return rows
