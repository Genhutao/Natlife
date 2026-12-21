"""Independent, simultaneous propagation over memories keyed by the same cue.

The existing pointer selects an answer. A second learned read performs multi-label
activation, including edges that lost the pointer competition. Only paths that
reach the same answer are counted as corroboration. A side branch is never a
training observation. Source ids are opaque and are not inputs to the network.
"""

from dataclasses import dataclass

import torch
from torch import nn

from .growth_graph import Q, R
from .neural_dialogue import restore

MOVES = ("faded", "context", "follow", "terminal", "revised")


@dataclass(frozen=True)
class Evidence:
    routes: tuple = ()
    revised: tuple = ()
    alternatives: tuple = ()
    related: tuple = ()
    origins: tuple = ()
    bounded: bool = False
    bindings: tuple = ()

    def report(self):
        return dict(
            routes=self.routes,
            revised=self.revised,
            alternatives=self.alternatives,
            related=self.related,
            origins=self.origins,
            bounded=self.bounded,
            **(dict(bindings=self.bindings) if self.bindings else {}),
        )

    @property
    def support(self):
        return tuple(
            dict.fromkeys(
                (
                    *[i for path in self.routes for i in path],
                    *[i for edge in self.origins for i in edge],
                    *[i for row in self.bindings for i in row["sources"]],
                )
            )
        )


def mentions(parents, items):
    # Follow at most eight references per path. Shared ancestors are emitted only once.
    parents = dict(parents)
    found = {}
    for i in items:
        for _ in range(8):
            if i not in parents or i in found:
                break
            found[i] = parents[i]
            i = parents[i]
    return tuple((dst, src) for src, dst in found.items())


class Spread(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(Q + R + 4, 64), nn.SiLU(), nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, len(MOVES))
        )

    def forward(self, question, kind, age, impact, earlier, later):
        return self.edge(
            torch.cat((question, kind, torch.stack((age / 12, impact, earlier, later), -1)), dim=-1)
        )

    def classify(self, x, values):
        n = x.start.shape[-1]
        position = torch.arange(n, device=values.device)
        peer = (x.kind @ x.kind.transpose(1, 2)) * x.same * x.valid[:, None].float()
        conflicts = peer * (1 - values)
        prior = (conflicts * (position[:, None] > position[None, :]).float()).amax(-1)
        after = (conflicts * (position[:, None] < position[None, :]).float()).amax(-1)
        return self(x.query[:, None].expand(-1, n, -1), x.kind, x.age, x.impact, prior, after)

    @classmethod
    def load(cls):
        ck = restore("n1_spread")
        if ck["labels"] != MOVES:
            raise ValueError("incompatible spreading activation")
        net = cls()
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def explain(self, x, values, turns, primary, settled, parents):
        # Paths are represented by edge indices, retaining provenance across converging branches.
        probabilities = self.classify(x, values).softmax(-1)[0]
        confidence, labels = probabilities.max(-1)
        actions = [
            MOVES[k] if c >= 0.72 and good else "faded"
            for k, c, good in zip(labels.tolist(), confidence.tolist(), x.valid[0].tolist(), strict=True)
        ]
        turn = turns.tolist()
        primary = tuple(primary)
        roots = torch.where(x.start[0] >= 0.75)[0].tolist()
        pending = [((), k) for k in roots]
        related, revised = {}, {}
        agreeing, alternatives = {}, {}
        if primary and settled:
            agreeing[primary] = None
        consumed = 0
        while pending and consumed < 512:
            history, i = pending.pop(0)
            if i in history:
                continue
            consumed += 1
            path = (*history, i)
            step = actions[i]
            if step == "follow":
                if len(path) < 8:
                    pending.extend(
                        (path, k) for k in torch.where(x.link[0, i] >= 0.75)[0].tolist() if k not in path
                    )
                related[i] = None
            elif step == "terminal":
                if settled and primary and float(values[0, i, primary[-1]]) >= 0.75:
                    agreeing[path] = None
                elif settled:
                    alternatives[path] = None
                else:
                    related[i] = None
            elif step == "context":
                related[i] = None
            elif step == "revised":
                revised[i] = None
        bounded = bool(pending) or max(len(agreeing), len(alternatives), len(related), len(revised)) > 32

        def paths(rows):
            return tuple(tuple(turn[i] for i in p) for p in tuple(rows)[:32])

        routes = paths(agreeing)
        used = set(primary) | {i for p in agreeing for i in p}
        different = {i for p in alternatives for i in p}
        beliefs = tuple(turn[i] for i in tuple(revised) if i not in used)[:32]
        left = tuple(turn[i] for i in tuple(related) if i not in used and i not in different)[:32]
        origins = mentions(parents, [turn[i] for i in used])
        return Evidence(routes, beliefs, paths(alternatives), left, origins, bounded)
