"""Predict short expression pieces plus control flow and identifier dependencies.

The only persisted symbol units are lexical fragments shorter than one line.
Each program has its own local recurrent state. Inference gets a single
question and that decoder's own prefix, never a set of example solutions.
"""

from __future__ import annotations

import ast
import re
import tokenize as tk
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .order_reader import surface
from .order_tokens import lexical, source
from .program_provenance import fingerprint
from .typed_actions_model import COMMON

HIDDEN = 104
DIM = 80
CLUSTER = 48
MAX_LEN = 260
UNK = 0
BEGIN = 1
END = 2
BOUND = 8
BREAKS = {
    "=",
    "+=",
    "-=",
    "*=",
    "|=",
    "//=",
    "%=",
    "^=",
    "&=",
    "return",
    "if",
    "for",
    "elif",
    "while",
    "yield",
    "in",
    "else",
    "and",
    "or",
}
SYNTACTIC = (
    "for",
    "while",
    "if",
    "elif",
    "else",
    "def",
    "return",
    "break",
    "continue",
    "from",
    "import",
    "try",
    "except",
    "yield",
)


def units(code):
    pieces = []
    current = []

    def emit():
        if current:
            pieces.append(tuple(current))
            current.clear()

    for kind, word in lexical(ast.unparse(ast.parse(code))):
        if word in BREAKS and kind in (tk.OP, tk.NAME):
            emit()
            pieces.append(((kind, word),))
        else:
            current.append((kind, word))
            if len(current) >= BOUND or kind == tk.NEWLINE:
                emit()
    emit()
    return tuple(pieces)


def unpack(units):
    return source([v for token in units for v in token])


def role(unit):
    for kind, word in unit:
        if kind == tk.INDENT:
            return 0
        if kind == tk.DEDENT:
            return 1
        if kind == tk.NEWLINE:
            return 2
        if word in SYNTACTIC:
            return 3 + SYNTACTIC.index(word)
        if kind == tk.OP:
            return 3 + len(SYNTACTIC)
    return 4 + len(SYNTACTIC)


def dependencies(seq):
    # One prediction per piece. Did it read a name previously seen in a
    # recent, remote or mixed region? Target extracted only at training time.
    last = {}
    result = []
    for i, unit in enumerate(seq):
        names = [s for kind, s in unit if kind == tk.NAME and s not in SYNTACTIC]
        flags = {0 if n not in last else 1 if i - last[n] <= 8 else 2 for n in names}
        result.append(sum(1 << j for j in flags))
        for n in names:
            last[n] = i
    return result


def cues(question):
    raw = surface(question)
    for pattern, s in COMMON:
        raw = re.sub(pattern, s, raw)
    anonymous = re.sub(r"[a-z_][a-z_0-9]*", "@", raw)
    pieces = set()
    for prefix, s in (("", raw), ("~", anonymous)):
        for n in range(1 if not prefix else 2, 5):
            for i in range(len(s) - n + 1):
                pieces.add(prefix + s[i : i + n])
    return pieces


def lexicon(data, limit=22528):
    counts = Counter()
    for q in data:
        counts.update(sorted(cues(q)))
    return {word: i + 1 for i, (word, n) in enumerate(counts.most_common(limit)) if n >= 3}


def indices(q, lex):
    return sorted(lex[g] for g in cues(q) if g in lex) or [0]


def bag(bags):
    sizes = torch.tensor([len(x) for x in bags])
    return torch.tensor([w for b in bags for w in b]), sizes.cumsum(0) - sizes, sizes.float().sqrt()


class Policy(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.terms = nn.EmbeddingBag(inputs, DIM, padding_idx=0, mode="sum")
        self.read = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM), nn.SiLU(), nn.LayerNorm(DIM))
        self.chunks = nn.Embedding(outputs, 48, padding_idx=0)
        self.recur = nn.GRU(48 + DIM, HIDDEN, batch_first=True)
        self.norm = nn.LayerNorm(HIDDEN)
        self.attach = nn.Linear(DIM, HIDDEN, bias=False)
        self.focus = nn.Linear(HIDDEN, HIDDEN)
        self.n = (outputs + CLUSTER - 1) // CLUSTER
        self.cluster = nn.Linear(HIDDEN, self.n)
        self.local = nn.Parameter(torch.randn(self.n, HIDDEN, CLUSTER) * 0.045)
        self.aux = nn.Linear(HIDDEN, 6 + len(SYNTACTIC) + 8)

    def encode(self, args):
        ids, start, size = args
        return self.read(self.terms(ids, start) / size[:, None])

    def forward(self, state, codes, h=None):
        obs = state[:, None, :].expand(-1, codes.shape[1], -1)
        seq, h = self.recur(torch.cat((obs, self.chunks(codes)), dim=-1), h)
        z = self.norm(seq)
        z = z + self.focus(z).sigmoid() * self.attach(state)[:, None, :]
        return z, h

    def loss(self, bags, src, tgt, control, uses):
        z, _ = self(self.encode(bags), src)
        ids = tgt != 0
        z = z[ids]
        y = tgt[ids]
        major = y // CLUSTER
        # Sort positions by output block to avoid duplicating an H x C
        # weight matrix for every training step.
        order = major.argsort()
        blocks = major.bincount(minlength=self.n).tolist()
        rows = z[order].split(blocks)
        logits = torch.cat(
            [a @ w for a, w in zip(rows, self.local.unbind(), strict=True) if a.numel()], 0
        )
        grp = self.cluster(z)
        occ = self.aux(z)
        main = F.cross_entropy(grp, major)
        local = F.cross_entropy(logits, y[order] % CLUSTER)
        loss = (
            main
            + local
            + 0.22 * F.cross_entropy(occ[:, :-8], control[ids])
            + 0.16 * F.cross_entropy(occ[:, -8:], uses[ids])
        )
        good = (grp.argmax(-1) == major)[order] & (logits.argmax(-1) == y[order] % CLUSTER)
        return loss, int(good.sum()), len(good)

    def next_token(self, z, limit):
        main = self.cluster(z).log_softmax(-1)
        # Search over just the current lexical piece, no candidate programs.
        logits = z @ self.local.transpose(0, 1).reshape(HIDDEN, -1)
        p = main[:, :, None] + logits.view(len(z), self.n, CLUSTER).log_softmax(-1)
        flat = p.flatten(1)[:, :limit]
        flat[:, :END] = -torch.inf
        return flat.max(-1)


class Writer:
    def __init__(self, saved):
        self.vocab = saved["terms"]
        self.chunks = saved["units"]
        self.net = Policy(len(self.vocab) + 1, len(self.chunks))
        self.net.load_state_dict(saved["weights"])
        self.net.eval()

    @torch.inference_mode()
    def generate(self, questions):
        return self.decode([indices(q, self.vocab) for q in questions])

    @torch.inference_mode()
    def decode(self, inputs):
        if not inputs:
            return []
        task = self.net.encode(bag(inputs))
        ids = torch.full((len(inputs), 1), BEGIN, dtype=torch.long)
        parts = [[] for _ in inputs]
        ended = set()
        h = None
        for _ in range(MAX_LEN):
            z, h = self.net(task, ids, h)
            _, y = self.net.next_token(z[:, 0], len(self.chunks))
            ids = y[:, None]
            for i, c in enumerate(y.tolist()):
                if i in ended:
                    continue
                if c == END:
                    ended.add(i)
                else:
                    parts[i].append(self.chunks[c])
            if len(ended) == len(inputs):
                break
        return [
            dict(answer=unpack(row), diag=dict(mode="program_recall", chunks=len(row), ended=i in ended))
            for i, row in enumerate(parts)
        ]


def generate(model, backup, queries):
    writer = Writer(model)
    outputs = []
    for q, row in zip(queries, writer.generate(queries), strict=True):
        outputs.append(dict(question_sha256=fingerprint(q), **row))
    return outputs
