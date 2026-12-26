"""Learn to compare a question with a complete draft, then write a fresh tree.

Both passes start from a blank lexical environment and use the original causal
AST grammar. The revision pass sees a latent representation of its own draft.
No course, oracle, retrieved solution, candidate execution or hand-coded
algorithm dispatcher is part of inference.
"""

from __future__ import annotations

from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from .program_actions import Invalid
from .program_binder import (
    DIM,
    EMBED,
    SUMMARY,
    WORDS,
    Binder,
    Writer,
    context_ids,
    pad,
    trace,
)
from .program_shape import ShapeBinder

SLOTS = 8
SPACE = 32
HIDDEN = 64
VARIANTS = ("revision", "draft", "plan_off")


def neighbors(x, step):
    zero = F.pad(x, (0, 0, step, step))
    return torch.cat((zero[:, : x.size(1)], x, zero[:, 2 * step :]), dim=-1)


class Reader(nn.Module):
    """Separate text and code encoders, producing comparable latent operations."""

    def __init__(self, width):
        super().__init__()
        self.feature = nn.Linear(width, HIDDEN)
        self.mix = nn.Linear(HIDDEN * 3, HIDDEN)
        self.wide = nn.Linear(HIDDEN * 3, HIDDEN)
        self.pool = nn.Linear(HIDDEN, SLOTS)
        self.head = nn.Sequential(nn.Linear(HIDDEN, SPACE), nn.LayerNorm(SPACE))

    def forward(self, inputs, mask):
        missing = mask.unsqueeze(-1)
        x = F.silu(self.feature(inputs)).masked_fill(missing, 0)
        x = (x + F.silu(self.mix(neighbors(x, 1)))).masked_fill(missing, 0)
        x = x + F.silu(self.wide(neighbors(x, 3)))
        scores = self.pool(x).transpose(1, 2).masked_fill(mask[:, None], -torch.inf)
        return self.head(scores.softmax(-1) @ x)


class Reasoner(nn.Module):
    def __init__(self, spec, widths, concepts):
        super().__init__()
        self.engine = (
            ShapeBinder(spec, widths)
            if widths
            else Binder(
                len(spec["vocab"]) + 2,
                len(spec["tags"]) + 1,
                spec["symbols"],
                spec["edges"],
            )
        )
        self.engine.edges = nn.Identity()  # Replaced by the shared graph objective.
        self.language = Reader(WORDS)
        self.program = Reader(EMBED + 24 + 12 + 12)
        self.meaning = nn.Linear(SLOTS * SPACE, concepts)
        self.planner = nn.Sequential(
            nn.Linear(SLOTS * SPACE, SUMMARY), nn.LayerNorm(SUMMARY)
        )
        self.plan_scale = nn.Parameter(torch.tensor(-1.6))
        self.contrast = nn.Sequential(
            nn.Linear(4 * SPACE, SPACE),
            nn.SiLU(),
            nn.Linear(SPACE, SPACE),
            nn.LayerNorm(SPACE),
        )
        self.agreement = nn.Sequential(
            nn.Linear(SLOTS * SPACE, 48), nn.SiLU(), nn.Linear(48, 1)
        )
        self.revise = nn.Sequential(nn.Linear(SLOTS * SPACE, SUMMARY), nn.Tanh())
        self.keys = nn.Linear(SPACE, SPACE, bias=False)
        self.query = nn.Linear(EMBED + 24 + 12 + 12, SPACE)
        self.intent = nn.Linear(SPACE, 2 * DIM)
        self.action = nn.Sequential(
            nn.Linear(2 * SPACE, 72), nn.SiLU(), nn.Linear(72, len(spec["symbols"]))
        )
        self.review_scale = nn.Parameter(torch.tensor(-0.8))

    def context(self, states):
        prev, field, stmt, expr = states[:, :, :4].unbind(-1)
        return torch.cat(
            (
                self.engine.prev(prev),
                self.engine.field(field),
                self.engine.parent(stmt),
                self.engine.parent(expr),
            ),
            dim=-1,
        )

    def question(self, x):
        mask = x[:, :, 0].eq(0)
        words = self.engine.words(x).sum(2)
        return self.language(F.dropout(words, 0.09, training=self.training), mask)

    def read_program(self, sequence):
        # The first column is the draft action, not the next target. It is
        # obtained only from the prior draft at inference.
        return self.program(self.context(sequence), sequence[:, :, 0].eq(0))

    def difference(self, q, d):
        diff = self.contrast(torch.cat((q, d, q - d, q * d), dim=-1))
        conflict = self.agreement(diff.flatten(1))
        return diff, conflict

    def condition(self, base, q, revision=None):
        summary, key, value, mask = base
        if q is None:
            return base, None
        change = self.plan_scale.sigmoid() * self.planner(q.flatten(1))
        if revision is not None:
            change = change + self.review_scale.sigmoid() * self.revise(
                revision.flatten(1)
            )
        new_summary = torch.cat(
            (summary[:, :SUMMARY] + change, summary[:, SUMMARY:]), dim=1
        )
        extra_k, extra_v = self.intent(q).chunk(2, dim=-1)
        return (
            (
                new_summary,
                torch.cat((key, extra_k.transpose(1, 2)), dim=2),
                torch.cat((value, extra_v), dim=1),
                torch.cat((mask, mask.new_zeros((len(mask), SLOTS))), dim=1),
            ),
            revision,
        )

    def encode(self, x, *, mode="draft", draft=None):
        base = self.engine.encode(x)
        if mode == "plan_off":
            return self.condition(base, None)
        q = self.question(x)
        if mode == "draft":
            return self.condition(base, q)
        if mode != "revision" or draft is None:
            raise ValueError("expected a complete draft before revision")
        delta, conflict = self.difference(q, self.read_program(draft))
        return self.condition(base, q, delta * conflict.sigmoid().unsqueeze(2))

    def forward(self, enc, states, hidden=None, **options):
        base, revision = enc
        logits, last = self.engine(base, states, hidden, **options)
        if revision is not None:
            query = self.query(self.context(states))
            match = (query @ self.keys(revision).transpose(1, 2)) * SPACE**-0.5
            selected = match.softmax(-1) @ revision
            adjustment = self.action(torch.cat((query, selected), dim=-1))
            logits = logits + self.review_scale.sigmoid() * adjustment
        return logits, last

    def objective(
        self, questions, states, y, marks, concepts, positive, drafts, corrupt, errors
    ):
        # Ground-truth AST features supervise only the alignment objective.
        # The base writer sees the question alone. Its revision receives a
        # separate clean or counterfactual draft explicitly sampled below.
        base = self.engine.encode(questions)
        q = self.question(questions)
        paired = self.read_program(drafts)
        candidate = self.read_program(corrupt)
        change, conflict = self.difference(q, candidate)
        delta = change * conflict.sigmoid().unsqueeze(2)
        first = self(self.condition(base, q), states)[0]
        second = self(self.condition(base, q, delta), states)[0]
        label_weight = marks.float()
        loss1 = weighted_loss(first, y, label_weight)
        loss2 = weighted_loss(second, y, label_weight)
        # Hard in-batch alternatives contain siblings with similar signatures.
        code = F.normalize(paired.flatten(1))
        words = F.normalize(q.flatten(1))
        sim = (words @ code.T) / 0.09
        ids = torch.arange(len(y), device=y.device)
        aligned = (F.cross_entropy(sim, ids) + F.cross_entropy(sim.T, ids)) * 0.5
        features = self.meaning(torch.cat((q, paired), dim=0).flatten(1))
        concept = F.binary_cross_entropy_with_logits(
            features, concepts.repeat(2, 1), pos_weight=positive
        )
        error_detection = F.binary_cross_entropy_with_logits(conflict.flatten(), errors)
        objective = (
            0.5 * (loss1 + loss2)
            + 0.08 * aligned
            + 0.22 * concept
            + 0.09 * error_detection
        )
        with torch.no_grad():
            selected = marks.gt(1)
            revised = second.argmax(-1).eq(y)
            correct = first.argmax(-1).eq(y)
            stats = torch.stack(
                (
                    y.ne(0).sum(),
                    (correct & y.ne(0)).sum(),
                    (revised & y.ne(0)).sum(),
                    selected.sum(),
                    (selected & correct).sum(),
                    (selected & revised).sum(),
                    sim.argmax(1).eq(ids).sum(),
                    conflict.flatten().ge(0).eq(errors.bool()).sum(),
                )
            )
        return objective, stats


def weighted_loss(logits, y, weights):
    ce = F.cross_entropy(logits.transpose(1, 2), y, ignore_index=0, reduction="none")
    return (ce * weights).sum() / weights.sum().clamp_min(1)


class Pass:
    """Per-batch conditioning without persistent, shared draft state."""

    def __init__(self, net, mode, drafts):
        self.net = net
        self.mode = mode
        self.drafts = drafts

    def encode(self, x):
        return self.net.encode(x, mode=self.mode, draft=self.drafts)

    def __call__(self, *args, **kwargs):
        return self.net(*args, **kwargs)


class ReasonWriter(Writer):
    def __init__(self, package, widths, concepts):
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {a: i for i, a in enumerate(self.symbols) if i >= 2}
        self.slots = {
            slot: frozenset(items) for slot, items in package["options"].items()
        }
        self.net = Reasoner(package, widths, concepts)
        self.net.load_state_dict(package["weights"])
        self.net.eval()

    def parse_draft(self, src):
        if src:
            try:
                _, events, states = trace(src)
                return torch.tensor(
                    [
                        (
                            self.actions[ev[2]],
                            *context_ids(st, 1, self.tags, self.actions)[1:4],
                        )
                        for ev, st in zip(events, states, strict=True)
                    ],
                    dtype=torch.long,
                )
            except (
                Invalid,
                KeyError,
                RecursionError,
                OverflowError,
                SyntaxError,
                ValueError,
            ):
                pass
        return torch.tensor([[1, 0, 0, 0]], dtype=torch.long)

    def write(self, questions, mode, drafts=None):
        instance = copy(self)
        instance.net = Pass(self.net, mode, drafts)
        rows = Writer.generate(instance, questions)
        for row in rows:
            row["diag"]["mode"] = "program_reason_" + mode
        return rows

    @torch.inference_mode()
    def generate(self, questions, *, mode="revision"):
        if mode not in VARIANTS:
            raise ValueError("unknown branch")
        if not questions:
            return []
        if mode != "revision":
            return self.write(questions, mode)
        initial = self.write(questions, "draft")
        drafts = pad([self.parse_draft(r["answer"]) for r in initial])
        result = self.write(questions, "revision", drafts)
        for row, prior in zip(result, initial, strict=True):
            row["diag"]["draft_ended"] = prior["diag"]["ended"]
            row["diag"]["changed"] = row["answer"] != prior["answer"]
        return result
