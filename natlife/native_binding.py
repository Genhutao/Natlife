"""Learn which entity, relation and content an event provides or seeks.

Only one message enters the encoder. Each of two slots proposes an address
and a value. A query uses the same address heads as a write. No previous
message, family id, candidate dictionary or gold target enters forward().
"""

from dataclasses import dataclass

import torch
from torch import nn

from .affective_memory import AffectiveMemory
from .neural_dialogue import restore
from .timeline import batch_text, decode

NAME = "n1_native_binding"
ROLES = ("none", "read", "write")
FIELDS = (
    "none",
    "where",
    "emotion",
    "parcel",
    "heard",
    "meal",
    "preference",
    "scene",
    "intention",
    "choice",
)
SLOTS = 2
SPANS = 3


@dataclass(frozen=True)
class Proposal:
    operation: str
    field: str
    subject: str
    condition: str
    value: str
    confidence: float


class Binder(nn.Module):
    def __init__(self):
        super().__init__()
        src = AffectiveMemory()
        self.tok = src.tok
        self.norm = src.norm
        self.stages = src.stages
        self.att = src.att
        self.reduce = src.reduce
        self.roles = nn.Linear(240, len(ROLES))
        self.fields = nn.Linear(240, len(FIELDS) * SLOTS)
        self.local = nn.Linear(self.tok.embedding_dim, 96)
        self.attend = nn.Linear(240, 96)
        self.out = nn.Linear(96, SLOTS * SPANS * 2)

    def forward(self, ids):
        mask = ids.gt(0).unsqueeze(-1)
        x = self.norm(self.tok(ids)) * mask
        for block in self.stages:
            x = block(x, mask)
        att = self.att(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        context = self.reduce((att @ x).flatten(1))
        proposal = self.out(torch.nn.functional.silu(self.local(x) + self.attend(context)[:, None]))
        spans = proposal.masked_fill(~mask, -1e4).transpose(1, 2)
        return self.roles(context), self.fields(context).view(len(ids), SLOTS, len(FIELDS)), spans

    @classmethod
    def load(cls, name=NAME):
        report = restore(name)
        if report["layout"] != (ROLES, FIELDS, SLOTS, SPANS):
            raise ValueError("unrecognized layout")
        net = cls()
        net.load_state_dict(report["model"])
        return net.eval()

    @torch.inference_mode()
    def propose(self, text):
        if not text:
            return ()
        tensor, length = batch_text([text])
        if int(length[0]) > 96:
            return ()
        roles, fields, spans = self(tensor)
        certainty, operation = roles[0].softmax(-1).max(-1)
        role = ROLES[int(operation)]
        if role == "none":
            return ()
        subprob, sub = fields[0].softmax(-1).max(-1)
        prob, parts = spans[0].softmax(-1).max(-1)
        parts = parts.view(SLOTS, SPANS, 2).tolist()
        prob = prob.view(SLOTS, -1).amin(-1)
        proposals = []
        for i, cls in enumerate(sub.tolist()):
            if not cls:
                continue
            conf = min(float(certainty), float(subprob[i]), float(prob[i]))
            data = []
            for start, end in parts[i]:
                if start == end == 0:
                    data.append("")
                elif 1 <= start <= end < int(length[0]) - 1:
                    data.append(decode(tensor[0, start : end + 1].tolist()))
                else:
                    break
            if len(data) == SPANS and bool(data[-1]) == (role == "write"):
                proposals.append(Proposal(role, FIELDS[cls], *data, conf))
        return tuple(proposals)
