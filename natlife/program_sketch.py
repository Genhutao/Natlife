"""Instruction-conditioned N1 code writer and independent revisions.

Only an accepted task, language, repetition flag and presence of an operand
are available on the next turn. The writer sees the resulting factors, not
an example, retrieved implementation, user message or a transcript.
"""

import json
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .neural_dialogue import restore
from .program_model import BOS, EOS
from .role_goal_plan import vector
from .word_inquiry import LIMIT, PARENT, inputs, shared

NAME = "n1_program_sketch"
LANG = ("none", "python", "cpp", "c")
TASK = ("none", "hello", "literal", "sum", "diff", "prod", "larger", "smaller")
COUNTS = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
# What the author said, not what to send.
KIND = ("other", "start", "revise", "language", "execution", "ask", "unclear")
REQUEST = (KIND, LANG, TASK, COUNTS)
# A typed episode is re-addressed only after an accepted response.
CONTEXT = (LANG, TASK, COUNTS, ("empty", "current", "earlier"))
ACT = ("pass", "write", "identify", "untested", "need_task", "need_language", "missing", "limited")
ARG = ("none", "fresh", "prior")
PLAN = (ACT, LANG, TASK, COUNTS, ARG)
CODE = (LANG[1:], TASK[1:], ("single", "loop"))
FORMAT = (REQUEST, CONTEXT, PLAN, CODE)
EMPTY = ("none", "none", "none", "empty")
TEXT_SLOT = "¤"
COUNT_SLOT = "§"


def tokens(lines):
    clean = ["".join(c.lower() if c.isascii() else c for c in s) for s in lines]
    x, o = inputs(clean)
    # Preserve distinctions between punctuation, digits and case-folded Latin
    # letters even though the general reader shares most of their embeddings.
    alphabet = torch.tensor(
        [
            [(1 + ord(c) if c.isascii() else 129 + ord(c) % 512) for c in s] + [0] * (x.size(1) - len(s))
            for s in clean
        ]
    )
    return x, o, alphabet


class Intent(nn.Module):
    def __init__(self):
        super().__init__()
        self.extra = nn.Embedding(641, 24, padding_idx=0)
        self.reduce = nn.Linear(80, 72)
        self.context = nn.ModuleList(
            nn.Conv1d(72, 72, 3, padding=d, dilation=d) for d in (1, 2, 1, 4, 1)
        )
        self.drop = nn.Dropout(0.065)
        self.anchor = nn.Conv1d(72, 2, 1)
        self.relevance = nn.Conv1d(72, 8, 1)
        self.factors = nn.Sequential(
            nn.Linear(72 * 9, 172), nn.SiLU(), nn.Dropout(0.04), nn.Linear(172, sum(map(len, REQUEST)))
        )

    def forward(self, features, valid, alphabet):
        m = valid.transpose(1, 2)
        h = torch.cat([features, self.extra(alphabet)], 2)
        z = (self.reduce(h) * valid).transpose(1, 2)
        for layer in self.context:
            z = (z + self.drop(F.silu(layer(z)))) * m
        scores = self.relevance(z).masked_fill(~m, -1e4).softmax(-1)
        bound = self.anchor(z).masked_fill(~m, -1e4)
        summary = torch.cat(((scores @ z.transpose(1, 2)).flatten(1), z.amax(-1)), 1)
        out = self.factors(summary).split(tuple(map(len, REQUEST)), 1)
        return *out, *bound.unbind(1)


class Edit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sum(map(len, REQUEST + CONTEXT)), 156),
            nn.SiLU(),
            nn.Linear(156, 148),
            nn.SiLU(),
            nn.Linear(148, sum(map(len, PLAN))),
        )

    def forward(self, x):
        return self.net(x * 5).split(tuple(map(len, PLAN)), 1)


class Writer(nn.Module):
    """Lexical decoder conditioned on a short program concept at every step."""

    def __init__(self, vocab):
        super().__init__()
        self.vocab = tuple(vocab)
        self.emb = nn.Embedding(len(vocab), 48, padding_idx=0)
        self.control = nn.Sequential(nn.Linear(sum(map(len, CODE)), 72), nn.SiLU(), nn.LayerNorm(72))
        self.rnn = nn.GRU(120, 128, batch_first=True)
        self.project = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, len(vocab)))

    def forward(self, factors, x, h=None):
        hidden = self.control(factors)[:, None, :].expand(-1, x.shape[1], -1)
        z, h = self.rnn(torch.cat((self.emb(x), hidden), 2), h)
        return self.project(z), h

    @torch.inference_mode()
    def generate(self, programs):
        facts = vector(programs, CODE)
        x = torch.full((len(programs), 1), BOS, dtype=torch.long)
        hidden = None
        result = [[] for _ in programs]
        ended = set()
        for _ in range(125):
            logits, hidden = self(facts, x, hidden)
            x = logits.argmax(-1)
            for j, k in enumerate(x.flatten().tolist()):
                if j in ended:
                    continue
                if k == EOS:
                    ended.add(j)
                elif k < 4:
                    return [None] * len(programs)
                else:
                    result[j].append(self.vocab[k])
            if len(ended) == len(programs):
                break
        return ["".join(v) if j in ended else None for j, v in enumerate(result)]


def decode(scores, schema, i=0):
    picks = [x[i].softmax(-1).max(-1) for x in scores]
    return tuple(c[int(h.indices)] for h, c in zip(picks, schema, strict=True)), min(
        float(h.values) for h in picks
    )


@dataclass(frozen=True)
class Request:
    fields: tuple
    text: str
    confidence: float


@dataclass(frozen=True)
class Operation:
    act: str
    lang: str
    task: str
    count: str
    source: str
    confidence: float


def read(z, t, i=0):
    fields, conf = decode(z[:4], REQUEST, i)
    if fields[0] == "other" or conf < 0.925:
        return
    content = ""
    if fields[2] == "literal":
        a, b = [q[i].softmax(-1).max(-1) for q in z[4:]]
        conf = min(conf, float(a.values), float(b.values))
        start, stop = int(a.indices), int(b.indices) + 1
        if not 0 <= start < stop <= len(t) or conf < 0.89:
            return
        content = t[start:stop]
    return Request(fields, content, conf)


def render(raw, task, count, content):
    # An arbitrary value is serialized as one literal, never reparsed as code
    # or as another decoder slot. No submitted program is executed here.
    n = COUNTS.index(count)
    if (
        not raw
        or n < 1
        or raw.count(COUNT_SLOT) != int(n > 1)
        or raw.count(TEXT_SLOT) != int(task == "literal")
    ):
        return
    if (task == "literal") != bool(content):
        return
    if any(ord(c) < 32 and c not in "\n\r\t" for c in content):
        return
    return raw.replace(COUNT_SLOT, str(n)).replace(TEXT_SLOT, json.dumps(content, ensure_ascii=False))


class Programmer:
    def __init__(self, reader, edit, writer):
        self.reader, self.edit, self.writer = reader, edit, writer

    @classmethod
    def load(cls, name=NAME):
        x = restore(name)
        if x["format"] != FORMAT or x["projection"] != PARENT:
            raise ValueError("code schema")
        layers = (Intent(), Edit(), Writer(x["vocab"]))
        for model, k in zip(layers, ("reader", "edit", "writer"), strict=True):
            model.load_state_dict(x[k])
            model.eval()
        return cls(*layers)

    @torch.inference_mode()
    def understand(self, base, t):
        if not 0 < len(t) <= LIMIT:
            return
        ids, o, ABC = tokens([t])
        return read(self.reader(*shared(base, ids, o), ABC), t)

    @torch.inference_mode()
    def decide(self, request, state):
        key = vector([request.fields + state], REQUEST + CONTEXT)
        labels, conf = decode(self.edit(key), PLAN)
        if labels[0] == "pass" or conf < 0.9:
            return
        return Operation(*labels, min(conf, request.confidence))

    @torch.inference_mode()
    def write(self, op, content=""):
        if op.act != "write" or op.lang == "none" or op.task == "none" or op.count == "none":
            return
        if op.task not in ("hello", "literal") and op.count != "one":
            return
        facts = (op.lang, op.task, "single" if op.count == "one" else "loop")
        raw = self.writer.generate([facts])[0]
        return render(raw, op.task, op.count, content)
