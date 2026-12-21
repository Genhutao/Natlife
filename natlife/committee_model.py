"""Learn to pool three independent episodic readers with a common source vocabulary."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .anchor_model import AnchorReader
from .everyday_model import ConversationalReader
from .exchange_model import FORMS, ExchangeReader
from .fact_model import DIM, LENGTH, OUTCOMES, Facts, Trace
from .neural_dialogue import restore
from .participant_model import ParticipantRead

READERS = ("n1_anchor", "n1_relay", "n1_everyday")
M = len(READERS)


@dataclass(frozen=True)
class CommitteeOutput(ParticipantRead):
    weights: torch.Tensor


class Committee(nn.Module):
    keep_questions = True
    forward = Facts.forward

    def __init__(self):
        super().__init__()
        self.d = (DIM + 1) * M
        self.members = nn.ModuleList([AnchorReader(), ExchangeReader(), ConversationalReader()])
        self.members.requires_grad_(False)
        self.attention = nn.Linear(self.d, 3)
        self.query = nn.Sequential(nn.Linear(3 * self.d, 144), nn.SiLU(), nn.LayerNorm(144))
        # Predict complementary trust in the answer type, the first/second
        # pointer, and its interpretation as a role. No task identifier is supplied.
        self.opinion = nn.Sequential(
            nn.Linear(2 * DIM + 4 + len(FORMS) + 4, 112), nn.SiLU(), nn.LayerNorm(112)
        )
        self.arbitrate = nn.Sequential(
            nn.Linear(144 + 112 * M, 196), nn.SiLU(), nn.Dropout(0.1), nn.Linear(196, M * 4)
        )

    def write(self, ids):
        records = [r.write(ids) for r in self.members]
        key = torch.cat([torch.cat((x.key, x.priority.unsqueeze(-1)), dim=-1) for x in records], dim=-1)
        priority = torch.stack([x.priority for x in records]).mean(0)
        return Trace(key, ids, records[0].valid, priority)

    def read(self, m, q, lag, *, ablate=""):
        def unpack(state, i):
            keys = state.key[..., i * (DIM + 1) : (i + 1) * (DIM + 1)]
            return Trace(keys[..., :DIM], state.tokens, state.valid, keys[..., DIM])

        votes = []
        evidence = []
        forms = []
        for i, member in enumerate(self.members):
            trace = unpack(m, i)
            pred = member.read(trace, unpack(q, i), lag, ablate=ablate)
            votes.append(pred)
            if hasattr(pred, "form"):
                p = pred.form.softmax(-1)
            else:
                p = F.pad(torch.ones_like(pred.kind[:, :1]), (0, len(FORMS) - 1))
            forms.append(p)
            position = pred.start.softmax(-1)
            spread = position.max(-1).values
            details = position @ trace.key.flatten(1, 2)
            precision = (pred.length.softmax(-1).max(-1).values * position).sum(-1)
            evidence.append(
                self.opinion(
                    torch.cat((details.flatten(1), pred.kind.softmax(-1), p, spread, precision), -1)
                )
            )
        attention = (
            self.attention(q.key).masked_fill(~q.valid[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        )
        request = self.query((attention @ q.key).flatten(1))
        preference = self.arbitrate(torch.cat((request, *evidence), -1)).reshape(-1, 4, M)
        if ablate in ("vote", "mix"):
            preference = preference * 0
        weights = (preference * 1.25).softmax(-1)

        def mix(items, w):
            z = torch.stack(items, dim=-1)
            return (z * w.reshape(*w.shape[:-1], *([1] * (z.ndim - w.ndim)), M)).sum(-1)

        def likelihood(field, w):
            values = [getattr(v, field).softmax(-1) for v in votes]
            return mix(values, w).clamp_min(1e-12).log()

        counts = weights[:, 0]
        selectors = weights[:, 1:3]
        return CommitteeOutput(
            kind=likelihood("kind", counts),
            start=likelihood("start", selectors),
            length=likelihood("length", selectors),
            salience=m.priority,
            heads=mix([o.heads for o in votes], counts),
            mix=mix([o.mix for o in votes], counts),
            bridge=likelihood("bridge", selectors[:, 0]),
            address=mix([o.address for o in votes], counts),
            form=mix(forms, weights[:, 3]).clamp_min(1e-12).log(),
            weights=weights,
        )


def load_committee(name="n1_committee"):
    d = restore(name)
    if (d["outcomes"], d["length"], d["readers"], d["forms"]) != (OUTCOMES, LENGTH, READERS, FORMS):
        raise ValueError("incompatible committee")
    net = Committee()
    net.load_state_dict(d["model"])
    return net.eval()
