"""Current-event encoder for directed speech and teaching episodes.

The model reads raw code points. A learned null address competes with each
character for each role. A separate head marks indexical *roles*, so that a
quoted sentence can be copied as-is without flipping pronouns in its body.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .verbatim import encode


FAMILY = ("pass", "relay", "teach")
EDIT = ("read", "new", "patch", "invert", "join")
ACTS = (
    "none", "chain", "source", "via", "target", "speaker", "listener", "quote", "forward",
    "pair", "teacher", "student", "ask", "show", "topic",
)
PERSON = ("absent", "name", "user", "agent")
ROLES = ("source", "via", "target", "object")
LABELS = (FAMILY, EDIT, ACTS, PERSON, ROLES)
WIDTH = 64


class Stage(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.local = nn.Conv1d(WIDTH, WIDTH * 2, 3, dilation=dilation, padding=dilation)
        self.drop = nn.Dropout(.04)

    def forward(self, x, mask):
        h = self.local((self.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
        return (x + self.drop(F.glu(h, dim=-1))) * mask


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(22024, WIDTH, padding_idx=0)
        self.norm = nn.LayerNorm(WIDTH)
        self.coords = nn.Linear(4, WIDTH)
        self.local = nn.ModuleList(Stage(d) for d in (1, 1, 2, 4, 8, 1))
        self.pool = nn.Linear(WIDTH, 6)
        self.relation = nn.Sequential(
            nn.Linear(WIDTH * 6, 192), nn.SiLU(), nn.LayerNorm(192), nn.Dropout(.07)
        )
        self.intents = nn.Linear(192, len(FAMILY) + len(EDIT) + len(ACTS))
        self.combine = nn.Linear(192, WIDTH)
        self.token = nn.Linear(WIDTH, WIDTH)
        self.slot = nn.Linear(WIDTH, len(ROLES) * 2)
        self.none = nn.Linear(192, len(ROLES) * 2)
        self.pov = nn.Sequential(
            nn.Linear(WIDTH * 2 + 1, 64), nn.SiLU(), nn.Linear(64, len(PERSON))
        )
        self.mentioned = nn.Sequential(nn.Linear(WIDTH * 2, 48), nn.SiLU(), nn.Linear(48, 2))

    @classmethod
    def warm(cls):
        model = cls()
        initial = restore("n1_polarity")["model"]["tok_emb.weight"]
        with torch.no_grad():
            model.emb.weight.copy_(initial)
        return model

    @classmethod
    def load(cls, name="n1_participant_frames"):
        data = restore(name)
        if data["labels"] != LABELS:
            raise ValueError("incompatible direction head")
        model = cls()
        model.load_state_dict(data["model"])
        return model.eval()

    def forward(self, ids):
        valid = ids.ne(0)
        mask = valid.unsqueeze(-1)
        rank = valid.float().cumsum(1)
        length = valid.sum(1, keepdim=True).clamp_min(1)
        pos = torch.stack((rank / length, (length - rank + 1) / length, rank.eq(1), rank.eq(length)), -1)
        emb = self.norm(self.emb(ids))
        x = (emb + self.coords(pos)) * mask
        for stage in self.local:
            x = stage(x, mask)
        att = self.pool(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        event = self.relation((att @ x).flatten(1))
        fam, edit, act = self.intents(event).split((len(FAMILY), len(EDIT), len(ACTS)), -1)
        binding = self.slot(F.gelu(self.token(x) + self.combine(event).unsqueeze(1)))
        offsets = torch.cat((self.none(event).unsqueeze(1), binding.masked_fill(~mask, -1e4)), 1)
        ptr = offsets.transpose(1, 2).softmax(-1)
        starts = ptr[:, ::2, 1:]
        pronouns = self.pov(torch.cat((starts[:, :3] @ emb, starts[:, :3] @ x, ptr[:, :6:2, :1]), -1))
        # The body may or may not actually contain a first/second person reference.
        # Sum the token evidence inside the predicted boundary interval.
        body = starts[:, 3].cumsum(1) * ptr[:, 7, 1:].flip(1).cumsum(1).flip(1)
        quote = self.mentioned(torch.cat((x, emb), -1))
        presence = (quote + (body.clamp_min(1e-8).log() * 3).unsqueeze(-1)).amax(1)
        return fam, edit, act, offsets.transpose(1, 2), pronouns, presence


def batch(texts):
    return encode(texts)
