"""An appraisal readout of the same learned emotion token space.

The only recurrent input is an accepted observation, never an assistant
sentence. A question cannot teach the reader that a compliment took place.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .affective_memory import W
from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller, vector
from .timeline import batch_text

NAME = "n1_reception_appraisal"
ITEMS = ("none", "cute", "ability", "caring", "jab")
ACT = (*ITEMS, "recall", "withdraw", "name_dispute", "unspecified")
OWNER = ("none", "host", "guest", "third")
VALENCE = ("none", "warm", "cold")
EVENT = (ACT, OWNER, VALENCE)
CUE = (ITEMS, ("absent", "present", "faded"))
REPLY = (
    "pass",
    "cute",
    "shy",
    "ability",
    "caring",
    "jab",
    "apology",
    "name_dispute",
    "unspecified",
    "recall_cute",
    "recall_ability",
    "recall_caring",
    "recall_jab",
    "unknown",
)
VOICE = (REPLY[1:], ("plain", "cat"), VARIANTS)
FORMAT = (EVENT, CUE, VOICE)


@dataclass(frozen=True)
class Assessment:
    move: str
    act: str
    valence: str
    confidence: float


def decision(scores, index=0):
    pred = [v[index].softmax(0).max(0) for v in scores]
    (move, owner, v, act) = [q[int(p.indices)] for q, p in zip((*EVENT, REPLY), pred, strict=True)]
    conf = min(float(p.values) for p in pred)
    if conf < 0.951 or move == "none" or act == "pass" or owner in ("none", "third"):
        return
    return Assessment(move, act, v, conf)


class Tone(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(W, 62)
        self.position = nn.Linear(4, 62, bias=False)
        self.layers = nn.ModuleList(nn.Conv1d(62, 62, 3, padding=d, dilation=d) for d in (1, 2, 1, 3))
        self.drop = nn.Dropout(0.08)
        self.salience = nn.Conv1d(62, 6, 1)
        self.factor = nn.Sequential(
            nn.Linear(62 * 7, 148), nn.SiLU(), nn.Dropout(0.06), nn.Linear(148, sum(map(len, EVENT)))
        )
        self.controller = nn.Sequential(
            nn.Linear(sum(map(len, EVENT + CUE)), 92), nn.SiLU(), nn.Linear(92, len(REPLY))
        )

    def forward(self, features, valid, context):
        p = valid.float().cumsum(1)
        n = p[:, -1:].clamp_min(1)
        coords = torch.cat([p / n, 1 - p / n, p.eq(1).float(), p.eq(n).float()], -1)
        z = ((self.project(features) + self.position(coords)) * valid).transpose(1, 2)
        mask = valid.transpose(1, 2)
        for layer in self.layers:
            z = (z + self.drop(F.silu(layer(z)))) * mask
        attn = self.salience(z).masked_fill(~mask, -1e4).softmax(-1)
        pooled = torch.cat(((attn @ z.transpose(1, 2)).flatten(1), z.amax(-1)), 1)
        factors = self.factor(pooled).split(tuple(map(len, EVENT)), 1)
        chosen = self.controller(torch.cat([*(a.softmax(1) for a in factors), context], 1) * 7)
        return *factors, chosen


def project(net, ids):
    return net.norm(net.tok(ids)), ids.ne(0).unsqueeze(-1)


class Appraisal:
    def __init__(self, reader, voice):
        self.reader, self.voice = reader, voice

    @torch.inference_mode()
    def read(self, net, text, cue):
        if not text or len(text) > 94:
            return
        ids = batch_text([text])[0]
        if ids.shape[1] > 96:
            return
        return decision(self.reader(*project(net, ids), vector([cue], CUE)))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["format"] != FORMAT:
            raise ValueError("appraisal schema")
        net = Tone()
        net.load_state_dict(ck["reader"])
        voice = Speller(VOICE, *ck["dictionary"])
        voice.load_state_dict(ck["voice"])
        return cls(net.eval(), voice.eval())
