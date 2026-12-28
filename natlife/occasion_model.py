"""Read a single utterance into an event, a question, or a change of focus.

Only local lexical features and the current utterance enter this encoder.
A downstream associative read sees neither this text nor prior prompts.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .lexical_reader import LexicalReader, lookup
from .neural_dialogue import restore
from .timeline import batch_text, decode

NAME = "n1_occasion"
MODES = ("ignore", "record", "amend", "append", "query", "narrow", "habit")
WORDS = ("person", "place", "food", "activity", "feeling")
FIELDS = (*WORDS, "weather", "period", "day")
ASK = ("none", *FIELDS)
PERIODS = ("", "早上", "中午", "下午", "晚上", "深夜")
WEATHER = ("", "下雨", "下雪", "晴天", "刮风", "阴天", "起雾", "很热", "很冷")
DAYS = (-1, *range(32))
LABELS = (MODES, ASK, DAYS, PERIODS, WEATHER)
SCHEMA = (*LABELS, WORDS)


def temporal_alias(text):
    """Map regional day names to an equivalent trained form without changing meaning."""
    return text.replace("上前天", "大前天").replace("大前日", "大前天")


@dataclass(frozen=True)
class Reading:
    action: str
    target: str
    days_ago: int
    period: int
    weather: int
    words: tuple[str, ...]
    confidence: float
    spans: tuple

    def attrs(self):
        return {k: w for k, w in zip(WORDS, self.words, strict=True) if w}


class OccasionReader(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.register_buffer("lexicon", seed.lexicon)
        self.register_buffer("features", seed.features)
        for name in ("tok", "norm", "lexical", "stages", "att", "reduce", "local", "attend", "drop"):
            setattr(self, name, getattr(seed, name))
        self.cats = nn.Linear(240, sum(map(len, LABELS)))
        self.select = nn.Linear(96, 2 * len(WORDS))
        self.absent = nn.Linear(240, 2 * len(WORDS))
        self.inside = nn.Linear(96, len(WORDS) + 1)

    def forward(self, ids, indices=None):
        if indices is None:
            indices = lookup(self.lexicon, ids)
        mask = ids.gt(0).unsqueeze(-1)
        gram = F.embedding(indices, self.features).flatten(2)
        x = self.norm(self.tok(ids) + self.lexical(self.drop(gram))) * mask
        for stage in self.stages:
            x = stage(x, mask)
        a = self.att(x).masked_fill(~mask, -1e4).transpose(1, 2).softmax(-1)
        z = self.reduce((a @ x).flatten(1))
        h = F.silu(self.local(x) + self.attend(z)[:, None])
        raw = self.select(h).masked_fill(ids.lt(3).unsqueeze(-1), -1e4)
        raw = torch.cat((self.absent(z)[:, None], raw[:, 1:]), 1).transpose(1, 2)
        return (*self.cats(z).split(tuple(map(len, LABELS)), dim=-1), raw, self.inside(h))

    @classmethod
    def load(cls, name=NAME):
        d = restore(name)
        if d["schema"] != SCHEMA:
            raise ValueError("incompatible event vocabulary")
        model = d["model"]
        net = cls(LexicalReader(model["lexicon"], model["features"]))
        net.load_state_dict(model)
        return net.eval()

    @torch.inference_mode()
    def read(self, text):
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 94:
            return None
        text = temporal_alias(text)
        ids, n = batch_text([text])
        if int(n[0]) > 96:
            return None
        *labels, spans, _ = self(ids)
        cats = [s[0].softmax(-1).max(-1) for s in labels]
        action, target, shift, period, weather = [int(p.indices) for p in cats]
        if action == 0:
            return None
        confidence = min(float(p.values) for p in cats)
        span = spans[0].softmax(-1).max(-1)
        coords = span.indices.reshape(-1, 2).tolist()
        used = set()
        words = []
        for first, last in coords:
            if first == last == 0:
                words.append("")
                continue
            if not (1 <= first <= last < int(n[0]) - 1) or used.intersection(range(first, last + 1)):
                return None
            try:
                words.append(decode(ids[0, first : last + 1].tolist()))
            except ValueError:
                return None
            used.update(range(first, last + 1))
        confidence = min(float(span.values.min()), confidence)
        return Reading(
            MODES[action],
            ASK[target],
            DAYS[shift],
            period,
            weather,
            tuple(words),
            confidence,
            tuple(map(tuple, coords)),
        )
