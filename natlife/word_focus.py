"""Jointly learn a speech act and the scope of a candidate participant.

An extended softmax shares the entire short-utterance network, including
attention, acoustic counts and both operand pointers, with Words. A separate
projection onto a small semantic space supports comparisons across turns.
"""

import torch
from torch import nn

from .neural_dialogue import restore
from .role_goal_plan import VARIANTS, Speller
from .word_use import ACTIONS, COUNTS, CUTOFF, LIMIT, Use, Words, inputs

NAME = "n1_word_focus"
INTENTS = (
    *ACTIONS,
    "deny_label",
    "reject_label",
    "not_address",
    "origin",
    "relate",
    "curious",
    "say_label",
    "peer_origin",
)
COPY = ("my_name", "recite", "deny_label", "reject_label")
# Semantic factors: broad referent and narrower communicative goal.
TOPICS = {
    "name": ("self", "label"),
    "origin": ("self", "reason"),
    "label": ("peer", "label"),
    "assigned": ("peer", "assign"),
    "peer_origin": ("peer", "reason"),
    "dispute": ("peer", "correct"),
    "imitate": ("speech", "produce"),
    "repeat": ("speech", "repeat"),
    "question": ("task", "ask"),
    "answer": ("task", "execute"),
    "constraint": ("task", "qualify"),
    "feeling": ("emotion", "share"),
    "support": ("emotion", "support"),
    "event": ("experience", "share"),
    "recall": ("experience", "ask"),
    "role": ("persona", "assign"),
    "leave": ("persona", "correct"),
    "reason": ("purpose", "reason"),
}
RELATIONS = ("same", "connected", "different")
REPLIES = (
    "ask_sound",
    "new_problem",
    "deny_label",
    "reject_label",
    "removed",
    "not_address",
    "origin",
    "origin_again",
    "role_origin",
    "curious",
    "say_unknown",
    "peer_origin",
    "peer_absent",
    "need_pair",
    "same",
    "connected",
    "different",
)
# Prefix distinct keys with a namespace even when topic and response share a name.
REPLIES = (*REPLIES, *("about_" + t for t in TOPICS))
PHRASES = (REPLIES, VARIANTS)
SCHEMA = (INTENTS, COUNTS, RELATIONS, TOPICS, PHRASES)


class Link(nn.Module):
    """Shared learned relation over agreement in each semantic factor."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 12), nn.SiLU(), nn.Linear(12, len(RELATIONS)))

    def forward(self, x):
        return self.net(x)

    @staticmethod
    def features(pairs):
        return torch.tensor(
            [[x == y for x, y in zip(TOPICS[a], TOPICS[b], strict=True)] for a, b in pairs],
            dtype=torch.float,
        )

    @torch.inference_mode()
    def predict(self, a, b):
        p = self(self.features([(a, b)]))[0].softmax(-1)
        i = int(p.argmax())
        return RELATIONS[i], float(p[i])


class Speech(Speller):
    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["schema"] != SCHEMA:
            raise ValueError("unexpected focus voice schema")
        m = cls(PHRASES, *d["dictionary"])
        m.load_state_dict(d["voice"], strict=True)
        return m.eval()

    def say(self, key, variant):
        return self.spell((key, VARIANTS[variant % len(VARIANTS)]))


class Focus(Words):
    def __init__(self):
        super().__init__()
        self.action[-1] = nn.Linear(96, len(INTENTS))
        self.link = Link()

    @classmethod
    def warm(cls, prior):
        m = cls()
        s = Words.load(prior).state_dict()
        for k, v in m.state_dict().items():
            if k.startswith("link."):
                continue
            if k.startswith("action.2."):
                v[: len(ACTIONS)].copy_(s[k])
                if v.ndim == 1:
                    v[len(ACTIONS) :].fill_(-3.0)
            else:
                v.copy_(s[k])
        return m

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != SCHEMA:
            raise ValueError("incompatible focus reader")
        obj = cls()
        obj.load_state_dict(ck["model"], strict=True)
        return obj.eval()

    @torch.inference_mode()
    def read(self, text, supported=False):
        text = text.strip()
        if not 0 < len(text) <= LIMIT:
            return
        context = torch.tensor([[not supported, supported]], dtype=torch.float)
        p = [h[0].softmax(-1).max(0) for h in self(*inputs([text]), context)]
        i, k, l, r = [int(x.indices) for x in p]
        if i == 0:
            return
        act = INTENTS[i]
        score = float(p[0].values)
        word = ""
        if act in COPY:
            if not 0 <= l <= r < len(text):
                return
            word = text[l : r + 1]
            score = min(score, float(p[2].values), float(p[3].values))
        if act == "call":
            if not supported or k == 0:
                return
            score = min(score, float(p[1].values))
        if score >= CUTOFF:
            return Use(act, COUNTS[k] if act == "call" else "none", word, score)
