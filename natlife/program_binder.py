"""A recurrent AST writer with lexical frame features and conditional text attention.

No prompt, full derivation or example program is part of the inference package.
The grammar enforces lexical visibility.  The learned policy scores legal moves
using both absolute register and relative binding positions.
"""

from __future__ import annotations

import ast
import re
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .order_concepts import canonical
from .program_actions import Grammar, Invalid, require
from .typed_actions_model import COMMON, declaration

HIDDEN = 128
WORDS = 48
SUMMARY = 80
HEADS = 8
DIM = 24
EMBED = 40
MAX_INPUT = 400
MAX_STEPS = 420
INPUT_WORDS = 18432
CONTROL = (6, 40, 6, 24, 10, 40, 12)


def sentence(text):
    """Mask arbitrary identifier names while preserving indexed operands."""
    value = canonical(text)
    for regex, replacement in COMMON:
        value = re.sub(regex, replacement, value)
    params = declaration(text)
    if params:
        value = chr(0xE100 + len(params)) + value
    return value[:MAX_INPUT] or "?"


def vocabulary(texts):
    counts = Counter()
    for text in texts:
        q = sentence(text)
        counts.update(sorted({q[i : i + n] for n in range(1, 5) for i in range(len(q) - n + 1)}))
    items = sorted(counts, key=lambda x: (-counts[x], x))[:INPUT_WORDS]
    return {w: i + 2 for i, w in enumerate(items) if counts[w] >= 2 or len(w) == 1}


def vector(text, vocab):
    q = sentence(text)
    return torch.tensor(
        [
            [vocab.get(q[i], 1)] + [vocab.get(q[i : i + n], 0) if i + n <= len(q) else 0 for n in (2, 3, 4)]
            for i in range(len(q))
        ],
        dtype=torch.int32,
    )


def pad(items):
    return pad_sequence(items, batch_first=True)


class Frames(Grammar):
    """The action input is computed before seeing the current decision."""

    def __init__(self, policy=None):
        super().__init__(policy, limit=MAX_STEPS)
        self.stmts = []
        self.exprs = []
        self.ordinals = []
        self.states = []

    def block(self, nodes, scope):
        self.ordinals.append(0)
        try:
            return super().block(nodes, scope)
        finally:
            self.ordinals.pop()

    def stmt(self, a, node):
        self.stmts.append(a)
        try:
            return super().stmt(a, node)
        finally:
            self.stmts.pop()
            self.ordinals[-1] += 1

    def expr(self, node, tag, want=None):
        self.exprs.append(())
        try:
            return super().expr(node, tag, want)
        finally:
            self.exprs.pop()

    def context(self, slot, tag):
        parent = self.exprs[-2:] if self.exprs else ()
        expr = next((x for x in reversed(parent) if x), ())
        numbers = (
            len(self.frames),
            self.frame.locals if self.frames else 0,
            self.frame.loops if self.frames else 0,
            self.ordinals[-1] if self.ordinals else 0,
            len(self.stmts),
            len(self.live),
            len(self.exprs),
        )
        return (
            (slot, tag),
            self.stmts[-1] if self.stmts else (),
            expr,
            *(min(n, cap) for n, cap in zip(numbers, CONTROL, strict=True)),
        )

    def step(self, slot, tag, truth, allowed=lambda a: True):
        self.states.append(self.context(slot, tag))
        action = super().step(slot, tag, truth, allowed)
        if slot == "expr":
            self.exprs[-1] = action
        return action


def trace(code):
    from .construct_flow import read_before_write

    root = ast.parse(code)
    require(len(root.body) == 1 and isinstance(root.body[0], ast.FunctionDef), "entry")
    fn = root.body[0]
    require(
        fn.name == "solve"
        and not fn.decorator_list
        and not fn.returns
        and not getattr(fn, "type_params", ())
        and not read_before_write(code),
        "signature or read before write",
    )
    tree = Frames()
    result = tree.start(fn)
    return result, tree.events, tree.states


def context_ids(state, prev, tags, actions):
    field, stmt, expr, *values = state
    return (prev, tags.get(field, 0), actions.get(stmt, 0), actions.get(expr, 0), *values)


def relative_names(symbols):
    """Compile a feature lookup, not a program. Index by frame, locals, action."""
    registers = []
    for i, a in enumerate(symbols):
        if a and a[0] in ("load", "write"):
            match = re.fullmatch(r"([va])(\d+)_(\d+)", a[1])
            if match:
                registers.append((i, a[0], match[1], int(match[2]), int(match[3])))
    table = torch.zeros((CONTROL[0] + 1, CONTROL[1] + 1, len(registers)), dtype=torch.long)
    for j, (_, op, kind, frame, k) in enumerate(registers):
        for depth in range(1, CONTROL[0] + 1):
            offset = 32 if op == "write" else 0
            if kind == "a":
                table[depth, :, j] = offset + 1 + min(k, 7) + 8 * (depth - 1 != frame)
            elif depth - 1 != frame:
                table[depth, :, j] = offset + 17
            else:
                table[depth, :, j] = offset + 18 + (torch.arange(CONTROL[1] + 1) - k - 1).clamp(0, 13)
    return [r[0] for r in registers], table


class Binder(nn.Module):
    def __init__(self, words, fields, symbols, edges):
        super().__init__()
        self.words = nn.Embedding(words, WORDS, padding_idx=0)
        self.local = nn.Sequential(nn.LayerNorm(WORDS), nn.Linear(WORDS, 64), nn.SiLU())
        self.pool = nn.Linear(64, HEADS)
        self.text = nn.Linear(64, 2 * DIM)
        self.reduce = nn.Sequential(nn.Linear(HEADS * DIM, SUMMARY), nn.LayerNorm(SUMMARY))
        self.edges = nn.Linear(SUMMARY, edges)
        self.prev = nn.Embedding(len(symbols), EMBED, padding_idx=0)
        self.field = nn.Embedding(fields, 24, padding_idx=0)
        self.parent = nn.Embedding(len(symbols), 12, padding_idx=0)
        self.counts = nn.ModuleList(nn.Embedding(k + 1, 4) for k in CONTROL)
        self.gru = nn.GRU(EMBED + 24 + 24 + 4 * len(CONTROL) + SUMMARY, HIDDEN, batch_first=True)
        self.norm = nn.LayerNorm(HIDDEN)
        self.query = nn.Linear(HIDDEN, DIM)
        self.gate = nn.Linear(HIDDEN, HIDDEN)
        self.task = nn.Linear(SUMMARY, HIDDEN, bias=False)
        self.focus = nn.Linear(DIM, HIDDEN, bias=False)
        self.emit = nn.Linear(HIDDEN, len(symbols))
        self.relative = nn.Linear(HIDDEN, 64)
        subset, table = relative_names(symbols)
        self.register_buffer("named", torch.tensor(subset, dtype=torch.long), persistent=False)
        self.register_buffer("binding", table, persistent=False)

    def encode(self, inputs):
        mask = inputs[:, :, 0].eq(0)
        words = F.dropout(self.words(inputs), p=0.12, training=self.training).sum(2)
        local = self.local(words)
        key, value = self.text(local).chunk(2, dim=-1)
        scores = self.pool(local).transpose(1, 2).masked_fill(mask[:, None], -torch.inf)
        summary = self.reduce((scores.softmax(-1) @ value).flatten(1))
        return summary, key.transpose(1, 2), value, mask

    def forward(self, enc, states, hidden=None, *, scope=True, attention=True, binding=True):
        summary, keys, values, mask = enc
        prev, field, stmt, expr, *numbers = states.unbind(-1)
        ctx = [self.parent(stmt), self.parent(expr)]
        ctx.extend(layer(x) for layer, x in zip(self.counts, numbers, strict=True))
        structure = torch.cat(ctx, -1)
        if not scope:
            structure = torch.zeros_like(structure)
        repeated = summary[:, None].expand(-1, states.shape[1], -1)
        x = torch.cat((self.prev(prev), self.field(field), structure, repeated), -1)
        h, last = self.gru(x, hidden)
        z = self.norm(h)
        informed = self.task(summary)[:, None]
        if attention:
            weights = (self.query(z) @ keys) * (DIM ** -0.5)
            attended = weights.masked_fill(mask[:, None], -torch.inf).softmax(-1) @ values
            informed = informed + self.focus(attended)
        y = z + self.gate(z).sigmoid() * informed
        logits = self.emit(y)
        if binding and len(self.named):
            relative = self.binding[numbers[0].long(), numbers[1].long()]
            scores = self.relative(y).gather(-1, relative)
            logits = logits.index_add(-1, self.named, scores)
        return logits, last

    def loss(self, primary, paired, states, targets, weights, edges, edge_weights):
        both = self.encode(torch.cat((primary, paired), 0))
        n = len(primary)
        z = both[0]
        auxiliary = F.binary_cross_entropy_with_logits(
            self.edges(z), edges.repeat(2, 1), pos_weight=edge_weights
        )
        paired_cost = 1 - F.cosine_similarity(z[:n], z[n:]).mean()
        logits, _ = self(tuple(x[:n] for x in both), states)
        cost = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none", ignore_index=0)
        objective = (cost * weights).sum() / weights.sum()
        loss = objective + 0.22 * auxiliary + 0.08 * paired_cost
        with torch.no_grad():
            hit = logits.argmax(-1).eq(targets)
            return loss, torch.stack((
                (hit & targets.ne(0)).sum(),
                targets.ne(0).sum(),
                (hit & (weights > 1)).sum(),
                (weights > 1).sum(),
            ))


class Writer:
    """One greedy derivation per text. Greenlets batch deterministic grammar calls."""

    def __init__(self, package):
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {a: i for i, a in enumerate(self.symbols) if i >= 2}
        self.net = Binder(len(self.vocab) + 2, len(self.tags) + 1, self.symbols, package["edges"])
        self.net.load_state_dict(package["weights"])
        self.net.eval()
        self.slots = {}
        for slot, choices in package["options"].items():
            self.slots[slot] = frozenset(choices)

    @torch.inference_mode()
    def generate(self, questions, *, text=True, scope=True, attention=True, binding=True):
        from greenlet import getcurrent, greenlet

        if not questions:
            return []
        inputs = pad([vector(q, self.vocab) for q in questions])
        enc = self.net.encode(inputs)
        if not text:
            enc = (*[torch.zeros_like(x) for x in enc[:3]], enc[-1])
        main = getcurrent()

        def derive():
            def step(slot, tag, allowed):
                prev = self.actions[tree.events[-1][2]] if tree.events else 1
                state = context_ids(tree.states[-1], prev, self.tags, self.actions)
                order = main.switch(state)
                choices = self.slots[slot]
                for i in order:
                    if i in choices and allowed(self.symbols[i]):
                        return self.symbols[i]
                raise Invalid("no legal action")

            tree = Frames(step)
            try:
                code = tree.start()
            except (Invalid, RecursionError, OverflowError):
                code = ""
            return dict(answer=code, diag=dict(mode="program_binder", ended=bool(code), steps=len(tree.events)))

        workers = [greenlet(derive) for _ in questions]
        states = [w.switch() for w in workers]
        h = None
        dummy = (0,) * (4 + len(CONTROL))
        while any(not w.dead for w in workers):
            batch = torch.tensor([dummy if w.dead else s for w, s in zip(workers, states, strict=True)])
            logits, h = self.net(enc, batch[:, None], h, scope=scope, attention=attention, binding=binding)
            ranks = logits[:, 0].argsort(-1, descending=True).tolist()
            for i, w in enumerate(workers):
                if not w.dead:
                    states[i] = w.switch(ranks[i])
        return states

