"""A supervised, phrase-independent Chinese realization head for typed evidence.

Slots are filled only after a decision. It cannot look up a test question
or name, and cannot invent a missing date, person or venue.
"""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore

FIELDS = "TKVWS"
# T = target descriptor, K = source speaker, V/W = values, S = list of relayers.
KINDS = {
    "missing": "T",
    "missing_reason": "T",
    "seek": "T",
    "not_enough": "T",
    "need_target": "",
    "put": "TV",
    "checked": "TV",
    "change": "TV",
    "change_from": "TVW",
    "removed": "T",
    "known": "TV",
    "basis_user": "TV",
    "basis_checked": "TV",
    "supported": "TV",
    "conflict": "TVW",
    "unconfirmed": "TV",
    "hypothesis": "TV",
    "rumor": "TV",
    "named_rumor": "TKV",
    "guess": "TV",
    "previous_hypothesis": "TV",
    "no_guess": "T",
    "denied": "TV",
    "who": "K",
    "test_yes": "TV",
    "test_no": "TVW",
    "unverified_test": "TV",
    "rumor_only": "T",
    "context": "TVW",
    "same_guess": "TV",
    "different": "TVW",
    "belief": "TKV",
    "holder": "K",
    "relay": "SK",
    "who_believes": "K",
    "believed_value": "KV",
    "reported_value": "KV",
    "disputed": "TVW",
    "belief_now": "TKVW",
    "no_source": "T",
    "no_belief": "T",
}
INTENTS = tuple(KINDS)
SCHEMA = (FIELDS, KINDS)


class Voice(nn.Module):
    kinds = KINDS
    schema = SCHEMA

    def __init__(self, alphabet, width):
        super().__init__()
        self.alphabet = alphabet
        self.intents = tuple(self.kinds)
        self.width = width
        self.register_buffer(
            "slots", torch.tensor([[float(f in self.kinds[k]) for f in FIELDS] for k in self.intents])
        )
        self.map = nn.Sequential(
            nn.Linear(len(self.intents) + 3 + len(FIELDS), 96),
            nn.SiLU(),
            nn.LayerNorm(96),
            nn.Linear(96, 128),
            nn.SiLU(),
            nn.Linear(128, len(alphabet) * width),
        )

    def forward(self, pattern, variant):
        return self.map(torch.cat((pattern, variant, pattern @ self.slots), -1)).reshape(
            len(pattern), self.width, len(self.alphabet)
        )

    @classmethod
    def load(cls, name="n1_claims_voice"):
        ck = restore(name)
        if ck["schema"] != cls.schema:
            raise ValueError("invalid realization head")
        net = cls(ck["alphabet"], ck["width"])
        net.load_state_dict(ck["model"])
        return net.eval()

    @torch.inference_mode()
    def utter(self, kind, variant, **values):
        scores = self(
            F.one_hot(torch.tensor([self.intents.index(kind)]), len(self.intents)).float(),
            F.one_hot(torch.tensor([variant % 3]), 3).float(),
        )
        seq = "".join(self.alphabet[j] for j in scores[0].argmax(-1)).partition("\0")[0]
        if (
            not seq
            or not seq.endswith(("。", "？"))
            or Counter(c for c in seq if c in FIELDS) != Counter(self.kinds[kind])
        ):
            raise ValueError("invalid slot program")
        if not all(values.get(c) for c in self.kinds[kind]):
            raise ValueError("unbound expression")
        return "".join(values[c] if c in FIELDS else c for c in seq)
