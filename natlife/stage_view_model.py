"""One-turn scene semantics conditioned on a short-lived, typed perspective.

The lexical branch only sees the new utterance. A second head sees that
representation and a phase, evidence kind, and food affordance. The same
utterance occurs under different conditions during training. Person and
amount pointers select non-overlapping spans of the current input.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import MOODS
from .neural_dialogue import restore
from .role_goal_plan import Speller, VARIANTS, vector
from .verbatim import encode

NAME = "n1_stage_view"
PHASES = ("outside", "playing", "past")
PARTIES = ("empty", "addressed", "reported", "refused")
CONTEXT = (PHASES, PARTIES, (False, True))
INTENTS = (
    "other", "to_peer", "peer_desire", "peer_refusal", "for_whom",
    "whose_desire", "sponsor", "refused", "received", "physical", "fiction",
    "exit_self", "identity", "past_role", "past_prop", "real_role",
)
ACTIONS = (
    "defer", "reserve", "wish", "decline", "for_peer", "no_portion", "want",
    "reported_want", "unknown_want", "unknown_request", "by_you", "no_desire",
    "unconfirmed", "in_scene", "prop_only", "back", "self", "mask", "prop", "body",
    "not_reported", "not_addressed",
)
PERSONAS = ("cat", "knight", "villain")
FORM = (ACTIONS[1:], VARIANTS)
EMOTE = (PERSONAS, MOODS, VARIANTS)
SCHEMA = ("role-view-2", CONTEXT, INTENTS, ACTIONS, FORM, EMOTE)
MAX_LEN = 86


@dataclass(frozen=True)
class Reading:
    intent: str
    move: str
    score: float
    peer: str = ""
    amount: str = ""


class Encoder(nn.Module):
    """Shared current-language features, typed attention and a state-conditioned decision."""

    def __init__(self, actions=None):
        super().__init__()
        self.actions = len(ACTIONS) if actions is None else actions
        self.embed = nn.Embedding(8193, 48, padding_idx=0)
        self.pos = nn.Linear(4, 48)
        self.convs = nn.ModuleList(nn.Conv1d(48, 48, 3, padding=d, dilation=d)
                                   for d in (1, 1, 2, 3, 5, 2))
        self.norm = nn.LayerNorm(48)
        self.weight = nn.Linear(48, 5)
        self.read = nn.Sequential(nn.Linear(48*6, 144), nn.SiLU(), nn.LayerNorm(144))
        self.intent = nn.Linear(144, len(INTENTS))
        self.context = nn.Linear(sum(map(len, CONTEXT)), 64)
        self.describe = nn.Linear(144, 64)
        self.choose = nn.Sequential(nn.Linear(64*3, 112), nn.SiLU(), nn.LayerNorm(112),
                                    nn.Linear(112, self.actions))
        self.boundary = nn.Linear(48, 4)
        self.null = nn.Linear(144, 4)

    def forward(self, ids, state):
        valid = ids.ne(0).unsqueeze(-1)
        length = valid.float().sum(1, keepdim=True).clamp_min(1)
        rank = valid.float().cumsum(1)
        features = torch.cat((rank/length, 1-rank/length, rank.eq(1).float(), rank.eq(length).float()), -1)
        x = (self.embed(torch.where(ids.ne(0), ids % 8192 + 1, 0)) + self.pos(features)) * valid
        for conv in self.convs:
            local = F.silu(conv(x.transpose(1, 2)).transpose(1, 2))
            x = (x + F.dropout(local, 0.065, self.training)) * valid
        x = self.norm(x)
        attention = self.weight(x).masked_fill(~valid, -1e4).transpose(1, 2).softmax(-1)
        h = self.read(torch.cat(((attention @ x).flatten(1), x.masked_fill(~valid, -1e4).amax(1)), -1))
        mem = self.context(state)
        clue = self.describe(h)
        choice = self.choose(torch.cat((clue, mem, clue*mem), -1))
        limits = torch.cat((self.null(h).unsqueeze(1), self.boundary(x).masked_fill(~valid, -1e4)), 1)
        return self.intent(h), choice, limits.transpose(1, 2)

    @torch.inference_mode()
    def scan(self, text, context):
        if not isinstance(text, str) or not 0 < len(text) <= MAX_LEN:
            return Reading("other", "defer", 0.0)
        logits, output, bounds = self(encode([text]), vector([context], CONTEXT))
        p, mode = logits[0].softmax(-1).max(0)
        q, selected = output[0].softmax(-1).max(0)
        score = min(float(p), float(q))
        intent, move = INTENTS[int(mode)], ACTIONS[int(selected)]
        question = intent == "whose_desire"
        if move not in ("reserve", "wish", "decline") and not question:
            return Reading(intent, move, score)
        confidence, where = bounds[0].softmax(-1).max(-1)
        pairs = where.view(2, 2).tolist()
        if question:
            # A concrete query such as "她本人想吃吗" selects one party.
            # Generic "谁想吃" questions retain a null span and no peer.
            a, b = pairs[0]
            if a == b == 0:
                return Reading(intent, move, score)
            if not 1 <= a <= b <= len(text) or b - a >= 8:
                return Reading(intent, "defer", 0.0)
            word = text[a-1:b]
            if not word.isalnum():
                return Reading(intent, "defer", 0.0)
            score = min(score, float(confidence[:2].min()))
            return Reading(intent, move, score, word)
        score = min(score, float(confidence.min()))
        parts, taken = [], set()
        for a, b in pairs:
            if a == b == 0:
                parts.append("")
                continue
            if not 1 <= a <= b <= len(text) or b - a >= 8 or taken.intersection(range(a, b+1)):
                return Reading(intent, "defer", 0.0)
            word = text[a-1:b]
            if not word.isalnum():
                return Reading(intent, "defer", 0.0)
            taken.update(range(a, b+1))
            parts.append(word)
        if not parts[0]:
            return Reading(intent, "defer", 0.0)
        return Reading(intent, move, score, *parts)


class Reader(nn.Module):
    def __init__(self, words, signs, actions=None):
        super().__init__()
        self.encoder = Encoder(actions)
        count = self.encoder.actions
        self.voice = Speller((ACTIONS[1:count], VARIANTS), *words)
        self.manner = Speller(EMOTE, *signs)

    @classmethod
    def load(cls, name):
        data = restore(name)
        weights = data["model"]
        choose_key = "encoder.choose.3.weight" if "encoder.choose.3.weight" in weights else "choose.3.weight"
        actions = int(weights[choose_key].shape[0])
        schema = data.get("schema")
        compatible = schema == SCHEMA or (
            isinstance(schema, tuple) and schema and schema[0] == "role-view-1" and actions == 20)
        if not compatible or not 1 <= actions <= len(ACTIONS):
            raise ValueError("unexpected perspective weights")
        net = cls(data["words"], data["signs"], actions)
        net.load_state_dict(data["model"])
        return net.eval()
