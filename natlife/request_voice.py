"""Role-conditioned words for numerical requests. Placeholders require evidence."""

from collections import Counter
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_state import ROLES
from .neural_dialogue import restore

NAME = "n1_request_voice"
SLOTS = dict(
    answer="V",
    tease="EK",
    decline="EK",
    describe="EK",
    why="EK",
    cancel="",
    ack="EK",
    offer="EK",
    clarify="",
    zero="",
    missing="",
    unverified="",
    omitted="",
    not_requested="",
    bad="",
    play="",
    serious="",
    free="",
    unresolved="",
    no_operand="",
)
KINDS = ("plus", "minus", "times", "split", "power", "mixed")
VARIANTS = 3


class Words(nn.Module):
    def __init__(self, alphabet, width):
        super().__init__()
        self.alphabet = alphabet
        self.width = width
        self.voice = nn.Sequential(
            nn.Linear(len(ROLES) + len(SLOTS) + VARIANTS, 108),
            nn.SiLU(),
            nn.Linear(108, 144),
            nn.LayerNorm(144),
            nn.Linear(144, width * len(alphabet)),
        )
        self.names = nn.Linear(len(KINDS), len(alphabet) * 4)

    def forward(self, views, names):
        x = torch.cat(
            [F.one_hot(v, n) for v, n in zip(views.T, (len(ROLES), len(SLOTS), VARIANTS))], 1
        ).float()
        return self.voice(x).reshape(-1, self.width, len(self.alphabet)), self.names(
            F.one_hot(names, len(KINDS)).float()
        ).reshape(-1, 4, len(self.alphabet))

    @classmethod
    def load(cls, name=NAME):
        ck = restore(name)
        if ck["schema"] != (ROLES, SLOTS, KINDS):
            raise ValueError("voice schema")
        net = cls(ck["alphabet"], ck["width"])
        net.load_state_dict(ck["model"])
        return net.eval().cache()

    @torch.inference_mode()
    def cache(self):
        keys = list(product(range(len(ROLES)), range(len(SLOTS)), range(VARIANTS)))
        rows, names = self(torch.tensor(keys), torch.arange(len(KINDS)))

        def decode(line):
            return "".join(self.alphabet[i] for i in line.argmax(1).tolist()).partition(chr(0))[0]

        self.kinds = {k: decode(row) for k, row in zip(KINDS, names)}
        self.views = {}
        for (i, j, v), row in zip(keys, rows):
            action = list(SLOTS)[j]
            s = decode(row)
            if Counter(c for c in s if c in "EKV") != Counter(SLOTS[action]) or not s:
                raise ValueError("invalid projection")
            self.views[ROLES[i], action, v] = s
        return self

    def express(self, role, action, v, **slots):
        if "K" in slots:
            slots["K"] = self.kinds[slots["K"]]
        if set(slots) != set(SLOTS[action]):
            raise ValueError("incomplete projection")
        return "".join(slots.get(c, c) for c in self.views[role, action, v % VARIANTS])
