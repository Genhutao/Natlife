"""Pool acoustic symbols without depending on how often a syllable is repeated.

This is a small shared lexical input to quotation and play. It sees no
speaker or intent. It cannot perform an action by itself.
"""

import torch
from torch import nn

from .neural_dialogue import restore
from .word_exchange import LIMIT, Exchange, Move

NAME = "n1_word_phonation"
TYPES = ("other", "meow", "bark", "quack")


class Phonation(nn.Module):
    def __init__(self, letters):
        super().__init__()
        self.table = {t: i + 2 for i, t in enumerate(letters)}
        self.emb = nn.Embedding(len(letters) + 2, 18, padding_idx=0)
        self.head = nn.Sequential(nn.Linear(36, 64), nn.SiLU(), nn.Linear(64, len(TYPES)))

    def encode(self, strings):
        width = max(map(len, strings))
        return torch.tensor(
            [[self.table.get(t, 1) for t in s] + [0] * (width - len(s)) for s in strings],
            dtype=torch.long,
        )

    def forward(self, ids):
        h = self.emb(ids)
        return self.head(
            torch.cat(
                [
                    h.masked_fill(ids.eq(0).unsqueeze(-1), -1e4).amax(1),
                    h.sum(1) / ids.ne(0).sum(1, keepdim=True).float().clamp_min(1),
                ],
                1,
            )
        )

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["types"] != TYPES:
            raise ValueError("phonation format")
        m = cls(d["letters"])
        m.load_state_dict(d["reader"])
        return m.eval()

    @torch.inference_mode()
    def read(self, t):
        if not 0 < len(t) <= LIMIT:
            return
        p = self(self.encode([t]))[0].softmax(-1).max(0)
        if int(p.indices) and float(p.values) > 0.985:
            return TYPES[int(p.indices)], float(p.values)


class Reader:
    def __init__(self, language, sound):
        self.language = language
        self.sound = sound

    @classmethod
    def load(cls, name, phonation):
        return cls(Exchange.load(name), Phonation.load(phonation))

    def read(self, text, cat=False, origin="empty", *, quoted=False):
        if cat or quoted:
            item = self.sound.read(text.strip())
            if quoted:
                if item:
                    return Move("example", item[0], "none", "none", item[1])
                return
            if item and item[0] == "meow":
                return Move("join", "none", "none", "play", item[1])
        m = self.language.read(text, cat, origin, quoted=quoted)
        if m and m.action == "join" and m.feeling == "play":
            return
        return m
