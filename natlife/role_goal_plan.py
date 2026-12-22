"""A learned transition and three parallel copy decoders for the N1 scene expert.

Only numeric state, event factors and selected current-turn spans enter a decision.
There is no dialogue text, state-to-response dictionary or inference prompt here.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .role_goal_model import AFFECT, INTENT, OBSTACLE, ROLES

PHASES = ("idle", "blocked", "declined", "free", "moving")
ACTS = ("silent", "ask", "specify", "explain", "adapt", "accept", "advance", "pause")
ACTIONS = (
    "none",
    "open",
    "illuminate",
    "cross",
    "guide",
    "lift",
    "reach",
    "mend",
    "tend",
    "other_gate",
    "wait_light",
    "seek_bridge",
    "ask_path",
    "use_cart",
    "ladder",
    "sewing",
    "rest",
)
PACE = ("normal", "urgent", "deliberate")
NEEDS = ("absent", "present")
VARIANTS = ("first", "second", "third")
CAST = (ROLES, AFFECT, NEEDS, VARIANTS)
AIM = (ACTS, PACE, VARIANTS)
MOTION = (ACTIONS, VARIANTS)
READ = (INTENT, PHASES, AFFECT, AFFECT, OBSTACLE, NEEDS)
WRITE = (PHASES, AFFECT, ACTS, ACTIONS, PACE)
FORMAT = (READ, WRITE, CAST, AIM, MOTION)


def vector(rows, schema):
    rows = torch.tensor(
        [[labels.index(x) for labels, x in zip(schema, row, strict=True)] for row in rows]
    )
    return torch.cat(
        [F.one_hot(v, len(labels)) for v, labels in zip(rows.T, schema, strict=True)], -1
    ).float()


class Transition(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(
            nn.Linear(sum(map(len, READ)), 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, sum(map(len, WRITE))),
        )

    def forward(self, x):
        return self.core(x).split(tuple(map(len, WRITE)), -1)

    def infer(self, observation):
        preds = [x.softmax(-1).max(-1) for x in self(vector([observation], READ))]
        return tuple(v[int(z.indices)] for z, v in zip(preds, WRITE, strict=True)), min(
            float(z.values) for z in preds
        )


class Speller(nn.Module):
    """Parallel per-position projections with a common character embedding and EOS."""

    def __init__(self, schema, steps, vocab):
        super().__init__()
        self.schema = schema
        self.vocab = vocab
        self.network = nn.Sequential(
            nn.Linear(sum(map(len, schema)), 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, steps * 32),
            nn.Unflatten(-1, (steps, 32)),
            nn.Linear(32, len(vocab)),
        )

    def forward(self, features):
        return self.network(features)

    def spell(self, factors):
        ids = self(vector([factors], self.schema))[0].argmax(-1).tolist()
        if 0 not in ids:
            return None
        return "".join(self.vocab[i] for i in ids[: ids.index(0)])


class Planner(nn.Module):
    def __init__(self, dictionaries):
        super().__init__()
        self.transition = Transition()
        self.voices = nn.ModuleList(
            Speller(schema, steps, vocab)
            for schema, (steps, vocab) in zip((CAST, AIM, MOTION), dictionaries, strict=True)
        )

    @classmethod
    def load(cls, name):
        data = restore(name)
        if data["format"] != FORMAT:
            raise ValueError("incompatible N1 role goal planner")
        model = cls(data["dictionaries"])
        model.load_state_dict(data["model"])
        return model.eval()

    def utter(self, role, decision, goal, obj, peer, variant):
        _, mood, act, action, pace = decision
        v = VARIANTS[variant % len(VARIANTS)]
        parts = ((role, mood, NEEDS[bool(peer)], v), (act, pace, v), (action, v))
        decoded = tuple(layer.spell(x) for layer, x in zip(self.voices, parts, strict=True))
        if None in decoded:
            return None
        # Verify pointer arity before dereferencing once. Copied characters cannot
        # become new addresses (including names that contain ASCII G, O, P).
        line = "".join(decoded)
        if (line.count("G"), line.count("O"), line.count("P")) != (
            1,
            int(action != "none"),
            int(bool(peer)),
        ):
            return None
        slots = {"G": goal, "O": obj, "P": peer}
        return "".join(slots.get(c, c) for c in line)
