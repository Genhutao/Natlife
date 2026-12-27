"""Causal pointers into a completed draft. No course, search or execution here."""

from __future__ import annotations

import ast
from copy import copy
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .program_actions import Invalid, require
from .program_binder import Frames, Writer, context_ids, pad, trace
from .program_repair import CONTEXT, HIDDEN


class Subtrees(Frames):
    """Record exact half-open subtree spans in the grammar's action order."""

    def __init__(self):
        super().__init__()
        self.ends = []

    def step(self, *args, **kwargs):
        out = super().step(*args, **kwargs)
        self.ends.append(len(self.events))
        return out

    def stmt(self, action, node):
        i = len(self.events) - 1  # the block already emitted the statement action
        result = super().stmt(action, node)
        self.ends[i] = len(self.events)
        return result

    def expr(self, node, tag, want=None):
        i = len(self.events)
        result = super().expr(node, tag, want)
        self.ends[i] = len(self.events)
        return result

    def target(self, node, role, value="unknown", mode="set"):
        i = len(self.events)
        result = super().target(node, role, value, mode)
        self.ends[i] = len(self.events)
        return result


def tree_tensor(source, tags, actions):
    """Validate the original entry point before collecting spans. Never execute it."""
    canonical, events, states = trace(source)
    tree = Subtrees()
    rendered = tree.start(ast.parse(source).body[0])
    require(
        rendered == canonical and events == tree.events and states == tree.states,
        "span drift",
    )
    tree.ends[0] = len(events)
    rows = [
        (actions[ev[2]], *context_ids(st, 1, tags, actions)[1:4], end)
        for ev, st, end in zip(events, states, tree.ends, strict=True)
    ]
    return canonical, torch.tensor(rows, dtype=torch.long), states


def draft_tensor(source, tags, actions):
    if source:
        try:
            return tree_tensor(source, tags, actions)[1]
        except (
            Invalid,
            KeyError,
            RecursionError,
            OverflowError,
            SyntaxError,
            ValueError,
        ):
            pass
    return torch.tensor([[1, 0, 0, 0, 1]], dtype=torch.long)


class Memory(NamedTuple):
    draft: torch.Tensor
    keys: torch.Tensor
    valid: torch.Tensor
    before: torch.Tensor
    positions: torch.Tensor


def subtree_means(x, ends, valid):
    """No padding contributes to a subtree, including in unequal length batches."""
    x = x.masked_fill(~valid[:, :, None], 0)
    cumulative = F.pad(x.cumsum(1), (0, 0, 1, 0))
    start = torch.arange(x.size(1), device=x.device)[None]
    end = ends.clamp(0, x.size(1))
    sums = cumulative.gather(1, end[:, :, None].expand_as(x)) - cumulative[:, :-1]
    return (sums / (end - start).clamp_min(1)[:, :, None]).masked_fill(
        ~valid[:, :, None], 0
    )


def scatter_copy(prob, ids, symbols):
    """Sum the mass of repeated actions. Column zero in prob means abstain."""
    out = prob.new_zeros((*prob.shape[:2], symbols))
    return out.scatter_add(2, ids[:, None, :].expand_as(prob[:, :, 1:]), prob[:, :, 1:])


class Alignment(nn.Module):
    """A pointer with a learned no-copy option and a bounded score contribution."""

    def __init__(self, tags, symbols, width=32):
        super().__init__()
        slot_ids = {}
        slots = torch.zeros(max(tags.values(), default=0) + 1, dtype=torch.long)
        for (slot, _), i in tags.items():
            slots[i] = slot_ids.setdefault(slot, len(slot_ids) + 1)
        self.register_buffer("slots", slots, persistent=False)
        self.symbols = symbols
        self.key = nn.Linear(CONTEXT, width)
        self.tree = nn.Linear(width * 2, width)
        self.query = nn.Linear(CONTEXT + HIDDEN, width)
        self.empty = nn.Linear(width, 1)
        self.matches = nn.Parameter(torch.tensor([1.0, 0.35, 0.35, 1.0]))
        self.distance = nn.Parameter(torch.tensor(0.1))
        self.scale = width**-0.5

    def prepare(self, draft, context):
        ids = draft[:, :, 0]
        valid = ids.gt(1) & draft[:, :, 1].gt(0)
        nodes = torch.tanh(self.key(context)).masked_fill(~valid[:, :, None], 0)
        means = subtree_means(nodes, draft[:, :, 4], valid)
        keys = self.tree(torch.cat((nodes, means), -1)).transpose(1, 2)
        before = F.pad(ids[:, :-1], (1, 0), value=1)
        positions = torch.arange(draft.size(1), device=draft.device)
        return Memory(draft, keys, valid, before, positions)

    def scores(self, memory, states, context, flow, offset=0):
        """Query uses only actions preceding the current step. The draft is read-only."""
        draft, keys, valid, before, positions = memory
        query = torch.tanh(self.query(torch.cat((context, flow), -1)))
        scores = (query @ keys) * self.scale
        here = torch.arange(states.size(1), device=states.device) + offset
        distance = (here[:, None] - positions[None]).abs().float().log1p()
        scores = scores - F.softplus(self.distance) * distance
        for k, column in enumerate((1, 2, 3, 0)):
            earlier = states[:, :, column, None]
            item = before if column == 0 else draft[:, :, column]
            matched = earlier.eq(item[:, None, :]) & earlier.ne(0)
            scores = scores + self.matches[k] * matched
        slot = self.slots[states[:, :, 1].long()]
        other = self.slots[draft[:, :, 1].long()]
        permitted = (
            valid[:, None]
            & slot[:, :, None].eq(other[:, None])
            & slot[:, :, None].ne(0)
        )
        scores = scores.masked_fill(~permitted, -torch.inf)
        return torch.cat((self.empty(query), scores), -1)

    def bonus(self, scores, memory):
        # Bounded additive evidence. An unavailable draft leaves every logit unchanged.
        return scatter_copy(scores.softmax(-1), memory.draft[:, :, 0], self.symbols)


class Revision:
    """Wrap a frozen repair writer for one revision, without modifying its draft pass."""

    def __init__(self, parent, head, draft, strength):
        self.parent = parent
        self.head = head
        self.draft = draft
        self.strength = strength

    def encode(self, x):
        raw = self.draft[:, :, :4]
        enc = self.parent.encode(x, mode="revision", draft=raw)
        memory = self.head.prepare(self.draft, self.parent.context(raw))
        return enc, memory

    def __call__(self, encoded, states, hidden=None, **options):
        enc, memory = encoded
        # The parent already computes a causal recurrent state for each decoded step.
        if states.size(1) != 1:
            raise ValueError("incremental revision requires precisely one prefix step")
        offset = hidden[2] if hidden is not None else 0
        logits, last = self.parent(enc, states, hidden, **options)
        flow = self.parent.repair.norm(last[1][0].transpose(0, 1))
        scores = self.head.scores(
            memory, states, self.parent.context(states), flow, offset
        )
        return logits + self.strength * self.head.bonus(scores, memory), last


class AlignedWriter:
    def __init__(self, parent, head, strength):
        self.parent = parent
        self.head = head.eval()
        self.strength = strength

    @torch.inference_mode()
    def generate(self, questions, *, mode="aligned"):
        if mode == "parent":
            return self.parent.generate(questions, mode="revision")
        if mode != "aligned":
            raise ValueError("expected parent or aligned")
        if not questions:
            return []
        first = self.parent.generate(questions, mode="draft")
        drafts = pad(
            [
                draft_tensor(row["answer"], self.parent.tags, self.parent.actions)
                for row in first
            ]
        )
        instance = copy(self.parent)
        instance.net = Revision(self.parent.net, self.head, drafts, self.strength)
        # Reuse the exact grammar, scope checks and greedy policy of the baseline.
        rows = Writer.generate(instance, questions)
        for row, old in zip(rows, first, strict=True):
            row["diag"].update(
                mode="program_align",
                draft_ended=old["diag"]["ended"],
                changed=row["answer"] != old["answer"],
            )
        return rows
