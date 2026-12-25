"""Read support requests and their owners jointly, from just this event.

The attribution heads share the listener's frozen affect features and the
earlier intention residual. Their positions address the current text only.
"""

import unicodedata
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F

from .affective_reception import (
    BASE,
    CUES,
    EVENTS,
    FORMAT,
    NEXT,
    REPLY,
    STYLE,
    VARIANTS,
    Decision,
    Reception,
    Speller,
    batch_text,
    restore,
    vector,
)
from .timeline import symbols

NAME = "n1_affective_reception_source"
KIND = ("other", "tell", "past", "read", "earlier", "report")
NEED = ("unknown", "listen", "advice")
TARGET = ("none", "user", "peer", "both")
HEADS = (KIND, NEED, NEED, TARGET)
SPEAK = (("tell", "past", "read", "earlier", "report"), TARGET, NEED, NEED, STYLE, VARIANTS)
LABELS = (FORMAT, HEADS, SPEAK)


@dataclass(frozen=True)
class Interest:
    event: str
    act: str
    confidence: float
    user: str
    peer: str
    owner: bytes | None


def interpret(out, i=0):
    return tuple((int(k), float(p)) for p, k in (v[i].softmax(0).max(0) for v in out))


def identity(label):
    return sha256(unicodedata.normalize("NFKC", label).encode("utf8")).digest()[:16] if label else b""


def signature(text, scores):
    (a, p), (b, q) = interpret(scores)
    if min(p, q) < 0.76:
        return None
    if a == b == 0:
        return b""
    # Byte fallback tokens for a single glyph must never misaddress the
    # following person's name. Both edges must lie on character boundaries.
    offsets = {0: 0}
    index = 0
    for i, ch in enumerate(text):
        index += len(tuple(symbols(ch)))
        offsets[index] = i + 1
    if a > b or a - 1 not in offsets or b not in offsets:
        return None
    return identity(text[offsets[a - 1] : offsets[b]])


def proposal(text, out):
    # The actual owner must be addressed independently of a state estimate.
    # A question has no new may-write fields. A missing owner is not a wildcard.
    votes = interpret(out[:4])
    kind, user, peer, scope = [col[j] for (j, p), col in zip(votes, HEADS, strict=True)]
    confidence = min(p for j, p in votes)
    if kind == "other" or scope == "none" or confidence < 0.88:
        return None
    certain = (user != "unknown", peer != "unknown")
    if kind in ("read", "earlier"):
        if any(certain):
            return None
    elif certain != (scope in ("user", "both"), scope in ("peer", "both")):
        return None
    owner = signature(text, out[4:6]) if scope != "user" else b""
    return Interest(kind, scope, confidence, user, peer, owner)


class SourceReader(Reception):
    def __init__(self):
        super().__init__()
        # A second attention map lets one statement bind both people even
        # when their requests have opposite polarities.
        self.tokens = nn.Linear(64, 72)
        self.relations = nn.ModuleList(nn.Conv1d(72, 72, 3, dilation=d, padding=d) for d in (1, 2, 1, 3))
        self.position = nn.Linear(4, 72, bias=False)
        self.pool = nn.Conv1d(72, 8, 1)
        self.span = nn.Conv1d(72, 2, 1)
        self.join = nn.Sequential(nn.Linear(72 * 9 + 168, 224), nn.SiLU(), nn.Dropout(0.09))
        self.rule = nn.Linear(224, sum(map(len, HEADS)))
        self.account = None

    @classmethod
    def continue_from(cls, data):
        net = cls()
        diff = net.load_state_dict(data["memory"], strict=False)
        if diff.unexpected_keys or any(
            k.split(".")[0] not in ("tokens", "relations", "position", "pool", "span", "join", "rule")
            for k in diff.missing_keys
        ):
            raise ValueError("incompatible listener")
        return net

    def finetune(self):
        super().finetune()
        self.join.train()
        return self

    def forward(self, ids, cues):
        values, event, features, support = super().sense(ids)
        act = self.policy(torch.cat((features, event.softmax(1) * 10, cues * 10), 1))
        valid = ids.ne(0).unsqueeze(-1)
        order = valid.float().cumsum(1)
        total = order[:, -1:].clamp_min(1)
        coords = torch.cat(
            [order / total, 1 - order / total, order.eq(1).float(), order.eq(total).float()], -1
        )
        z = ((self.tokens(self.norm(self.tok(ids))) + self.position(coords)) * valid).transpose(1, 2)
        live = valid.transpose(1, 2)
        for layer in self.relations:
            z = (z + self.dropout(F.silu(layer(z)))) * live
        bounds = self.span(z).masked_fill(~live, -1e4)
        w = self.pool(z).masked_fill(~live, -1e4).softmax(-1)
        relation = self.join(torch.cat(((w @ z.transpose(1, 2)).flatten(1), z.amax(-1), features), 1))
        factors = self.rule(relation).split(tuple(map(len, HEADS)), 1)
        return *factors, *bounds.unbind(1), event, act, support, *values

    @torch.inference_mode()
    def decide(self, text, cue):
        if not text or len(text) > 94:
            return
        ids = batch_text([text])[0]
        if ids.shape[-1] > 96:
            return
        out = self(ids, vector([(cue,)], (CUES,)))
        signals = proposal(text, out)
        if signals:
            return signals
        (s, p), (t, q) = interpret(out[6:8])
        confidence = min(p, q)
        if confidence < 0.93 or not s or not t:
            return
        return Decision(EVENTS[s], NEXT[t], confidence)

    @classmethod
    def trained(cls, affective, name=NAME):
        data = restore(name)
        if data["labels"] != LABELS or data["schema"] != FORMAT or data["base"] != BASE:
            raise ValueError("reception source format")
        net = cls()
        net.load_state_dict(data["memory"])
        net.speaker = Speller(REPLY, *data["dictionary"])
        net.speaker.load_state_dict(data["speaker"])
        net.account = Speller(SPEAK, *data["account_dictionary"])
        net.account.load_state_dict(data["account"])
        net.words = affective.base.words
        net.empty_age = affective.base.empty_age
        return net.eval()
