"""Question-conditioned type and data-flow learning with a draft error locator.

The writer gets a question, its own previous draft and its causal AST prefix.
Only the loss receives the teacher types or the location of a disagreement.
The lexical grammar and the three decoding protocols are unchanged.
"""

from __future__ import annotations

from time import monotonic
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .program_binder import EMBED
from .program_contract_state import ARGUMENTS, HIDDEN, KINDS, Ledger
from .program_reason import (
    SLOTS,
    SPACE,
    Reasoner,
    ReasonWriter,
    neighbors,
    weighted_loss,
)

ARITIES = ARGUMENTS + 1
TYPES = len(KINDS)
# Output schema only. The fit-side module resolves these names to supervision
# columns, so importing and running a writer never imports the course builder.
_ROWS = tuple(f"row{n}" for n in range(2, 6))
CUES = (
    *(f"result.{role}" for role in _ROWS),
    *(
        f"arg{i}.{role}"
        for i in range(ARGUMENTS)
        for role in (*_ROWS, "iter", "indexed", "feeds_update", "feeds_loop")
    ),
    "flow.For",
    "flow.While",
    "flow.comprehension",
    "flow.nested_loop",
    "flow.read_modify_write",
    "flow.indexed_write",
    "flow.unpack",
    "flow.many_loops",
    "call.range",
    "call.enumerate",
    "call.zip",
    "call.reversed",
)
FIELDS = ARITIES + (ARGUMENTS + 1) * TYPES + len(CUES)
CONTEXT = EMBED + 24 + 12 + 12


class Profile(NamedTuple):
    arity: torch.Tensor
    kinds: torch.Tensor
    cues: torch.Tensor

    def probabilities(self):
        return torch.cat(
            (
                self.arity.softmax(-1),
                self.kinds.softmax(-1).flatten(1),
                self.cues.sigmoid(),
            ),
            dim=1,
        )


class Review(NamedTuple):
    conflict: torch.Tensor
    location: torch.Tensor
    evidence: torch.Tensor
    local: torch.Tensor


def masked_cost(logits, labels):
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.flatten(),
        ignore_index=-1,
        reduction="sum",
    )
    return loss / labels.ge(0).sum().clamp_min(1)


class Repair(nn.Module):
    """Compare learned profiles, localize a discrepancy, and softly rescore actions."""

    def __init__(self, spec):
        super().__init__()
        symbols = spec["symbols"]
        self.profile = nn.Sequential(
            nn.Linear(SLOTS * SPACE, 128), nn.SiLU(), nn.Linear(128, FIELDS)
        )
        self.task = nn.Sequential(nn.Linear(FIELDS, SPACE), nn.LayerNorm(SPACE))
        self.flow = nn.GRU(CONTEXT + SPACE, HIDDEN, batch_first=True)
        self.norm = nn.LayerNorm(HIDDEN)
        self.ledger = Ledger(spec)
        self.next_kind = nn.Linear(HIDDEN, TYPES)
        self.proposal = nn.Linear(HIDDEN, len(symbols))
        self.flow_scale = nn.Parameter(torch.tensor(-1.9))
        self.arity_scale = nn.Parameter(torch.tensor(-0.7))
        roots = [(i, a[1]) for i, a in enumerate(symbols) if a and a[0] == "root"]
        if not roots or any(n >= ARITIES for _, n in roots):
            raise ValueError("unsupported signature arity")
        self.register_buffer(
            "roots", torch.tensor(roots, dtype=torch.long), persistent=False
        )

        self.compare = nn.Sequential(
            nn.Linear(SLOTS * SPACE + 3 * FIELDS, 64), nn.SiLU(), nn.Linear(64, SPACE)
        )
        self.node = nn.Linear(CONTEXT, SPACE)
        self.window = nn.Linear(3 * SPACE, SPACE)
        self.locate = nn.Linear(SPACE, 1)
        self.conflict = nn.Linear(2 * SPACE, 1)
        self.global_edit = nn.Linear(2 * SPACE, SPACE)
        self.local_edit = nn.Linear(SPACE + 1, SPACE)
        self.prefix = nn.Linear(HIDDEN, SPACE)
        self.gate = nn.Linear(SPACE, 1)
        self.edit = nn.Linear(SPACE, len(symbols))

    def describe(self, slots):
        logits = self.profile(slots.flatten(1))
        arity, types, cues = logits.split(
            (ARITIES, (ARGUMENTS + 1) * TYPES, len(CUES)), dim=1
        )
        return Profile(arity, types.view(-1, ARGUMENTS + 1, TYPES), cues)

    def inspect(self, request, draft, difference, conflict, context, padding):
        # Full-draft attention is allowed. No reference prefix or target action is read.
        a, b = request.probabilities(), draft.probabilities()
        comparison = self.compare(
            torch.cat((difference.flatten(1), a, b, a - b), dim=1)
        )
        node = F.silu(self.node(context)).masked_fill(padding[:, :, None], 0)
        local = torch.tanh(self.window(neighbors(node, 1)) + comparison[:, None])
        local = local.masked_fill(padding[:, :, None], 0)
        location = self.locate(local).squeeze(-1).masked_fill(padding, -torch.inf)
        weight = location.softmax(-1)
        focus = (weight[:, None] @ local).squeeze(1)
        evidence = torch.cat((comparison, focus), dim=1)
        return Review(
            conflict + self.conflict(evidence),
            location,
            self.global_edit(evidence),
            torch.cat((local, weight[:, :, None]), dim=2),
        )

    def action_flow(self, request, states, context, cache=None):
        """Compute once for both passes, using only earlier actions and predicted types."""
        history, memory = cache if cache is not None else (None, None)
        task = self.task(request.probabilities())[:, None].expand(
            -1, states.size(1), -1
        )
        h, last = self.flow(torch.cat((context, task), dim=2), history)
        h = self.norm(h)
        binding, addresses, prior, memory = self.ledger(
            h, states, request.kinds.softmax(-1), memory
        )
        proposal = self.proposal(h).index_add(-1, addresses, binding)
        # Share the soft arity evidence with the grammar's root logits. No
        # predicted type ever removes a legal action.
        root = request.arity[:, self.roots[:, 1]][:, None].expand(-1, h.size(1), -1)
        scores = (self.flow_scale.sigmoid() * proposal).index_add(
            -1, self.roots[:, 0], self.arity_scale.sigmoid() * root
        )
        return scores, h, prior, (last, memory)

    def correct(self, review, flow, offset):
        # Match the causal step to a draft location. After a length change the
        # writer still has the learned global discrepancy and its own new prefix.
        aligned = review.local[:, offset : offset + flow.size(1)]
        aligned = F.pad(aligned, (0, 0, 0, flow.size(1) - aligned.size(1)))
        edit = torch.tanh(
            self.prefix(flow) + self.local_edit(aligned) + review.evidence[:, None]
        )
        return (
            review.conflict.sigmoid()[:, None]
            * self.gate(edit).sigmoid()
            * self.edit(edit)
        )


class Repairer(Reasoner):
    """A strict extension of the parent state dict. All new weights live under repair."""

    def __init__(self, spec, widths, concepts):
        super().__init__(spec, widths, concepts)
        self.repair = Repair(spec)
        self._spec = {
            k: spec[k] for k in ("vocab", "tags", "symbols", "options", "edges")
        }

    def initialize_parent(self, package):
        if any(package[key] != value for key, value in self._spec.items()):
            raise ValueError("repair parent grammar or vocabulary changed")
        parent = package["weights"]
        expected = {k for k in self.state_dict() if not k.startswith("repair.")}
        if set(parent) != expected:
            raise ValueError("unexpected parent weight keys")
        missing, extra = self.load_state_dict(parent, strict=False)
        if extra or set(missing) != {"repair." + k for k in self.repair.state_dict()}:
            raise ValueError("incomplete parent transfer")
        return len(self._spec["vocab"])

    def review(self, q, request, draft):
        candidate = self.read_program(draft)
        difference, conflict = self.difference(q, candidate)
        review = self.repair.inspect(
            request,
            self.repair.describe(candidate),
            difference,
            conflict,
            self.context(draft),
            draft[:, :, 0].eq(0),
        )
        return difference * review.conflict.sigmoid()[:, None], review

    def encode(self, x, *, mode="draft", draft=None):
        base = self.engine.encode(x)
        if mode == "plan_off":
            return self.condition(base, None), None, None
        q = self.question(x)
        request = self.repair.describe(q)
        if mode == "draft":
            return self.condition(base, q), request, None
        if mode != "revision" or draft is None:
            raise ValueError("expected a complete draft before revision")
        delta, review = self.review(q, request, draft)
        return self.condition(base, q, delta), request, review

    def forward(self, enc, states, hidden=None, **options):
        parent, request, review = enc
        if request is None:
            return super().forward(parent, states, hidden, **options)
        prior, cache, offset = hidden if hidden is not None else (None, None, 0)
        logits, last = super().forward(parent, states, prior, **options)
        scores, flow, _, updated = self.repair.action_flow(
            request, states, self.context(states), cache
        )
        logits = logits + scores
        if review is not None:
            logits = logits + self.repair.correct(review, flow, offset)
        return logits, (last, updated, offset + states.size(1))

    def objective(
        self,
        questions,
        states,
        y,
        marks,
        concepts,
        positive,
        drafts,
        corrupt,
        errors,
        auxiliary=None,
        *,
        detailed=False,
    ):
        base = self.engine.encode(questions)
        q = self.question(questions)
        request = self.repair.describe(q)
        delta, review = self.review(q, request, corrupt)
        scores, flow, prior, _ = self.repair.action_flow(
            request, states, self.context(states)
        )
        first = super().forward(self.condition(base, q), states)[0] + scores
        second = super().forward(self.condition(base, q, delta), states)[0] + scores
        second = second + self.repair.correct(review, flow, 0)

        # The clean code, supervision and first-error locations enter after both
        # predictions. They never parameterize a decoding decision.
        paired = self.read_program(drafts)
        similarity = F.normalize(q.flatten(1)) @ F.normalize(paired.flatten(1)).T / 0.09
        ids = torch.arange(len(y), device=y.device)
        aligned = (
            F.cross_entropy(similarity, ids) + F.cross_entropy(similarity.T, ids)
        ) / 2
        concept = F.binary_cross_entropy_with_logits(
            self.meaning(torch.cat((q, paired), dim=0).flatten(1)),
            concepts.repeat(2, 1),
            pos_weight=positive,
        )
        detect = F.binary_cross_entropy_with_logits(review.conflict.flatten(), errors)
        weights = marks.float()
        loss = (
            0.5 * (weighted_loss(first, y, weights) + weighted_loss(second, y, weights))
            + 0.08 * aligned
            + 0.22 * concept
            + 0.09 * detect
        )
        if auxiliary is None:
            auxiliary = (
                y.new_full((len(y), ARGUMENTS + 2), -1),
                q.new_full((len(y), len(CUES)), -1),
                torch.full_like(y, -1),
                y.new_full((len(y),), -1),
            )
        contract, structure, kinds, positions = auxiliary
        observed = self.repair.describe(paired)
        arity = masked_cost(
            torch.cat((request.arity, observed.arity)), contract[:, 0].repeat(2)
        )
        typed = masked_cost(
            torch.cat((request.kinds, observed.kinds)), contract[:, 1:].repeat(2, 1)
        )
        cue_target = structure.repeat(2, 1)
        cue_loss = F.binary_cross_entropy_with_logits(
            torch.cat((request.cues, observed.cues)),
            cue_target.clamp_min(0),
            reduction="none",
        )
        cues = (cue_loss * cue_target.ge(0)).sum() / cue_target.ge(0).sum().clamp_min(1)
        expected = self.repair.next_kind(flow)
        before = kinds[:, :-1].masked_fill(states[:, 1:, 0].ne(y[:, :-1]), -1)
        binding = masked_cost(expected, kinds) + masked_cost(prior[:, 1:], before)

        # No position is fabricated for empty, identical or unparseable drafts.
        valid = positions.ge(0)
        index = positions.clamp_min(0)
        truth = y[ids, index].masked_fill(~valid, -1)
        repair = masked_cost(second[ids, index], truth)
        locate = masked_cost(review.location, positions)
        loss = loss + 0.15 * arity + 0.20 * typed + 0.12 * cues + 0.06 * binding
        loss = loss + 0.16 * repair + 0.045 * locate
        with torch.no_grad():
            hit, fixed = first.argmax(-1).eq(y), second.argmax(-1).eq(y)
            live, forks = y.ne(0), marks.gt(1)
            stats = torch.stack(
                (
                    live.sum(),
                    (hit & live).sum(),
                    (fixed & live).sum(),
                    forks.sum(),
                    (hit & forks).sum(),
                    (fixed & forks).sum(),
                    similarity.argmax(1).eq(ids).sum(),
                    review.conflict.flatten().ge(0).eq(errors.bool()).sum(),
                )
            )
            if detailed:
                extra = torch.stack(
                    (
                        valid.sum(),
                        (valid & hit[ids, index]).sum(),
                        (valid & fixed[ids, index]).sum(),
                        review.location.argmax(-1).eq(positions).sum(),
                        request.arity.argmax(-1).eq(contract[:, 0]).sum(),
                        contract[:, 1:].ge(0).sum(),
                        request.kinds.argmax(-1).eq(contract[:, 1:]).sum(),
                        kinds.ge(0).sum(),
                        expected.argmax(-1).eq(kinds).sum(),
                    )
                )
                return loss, stats, extra
        return loss, stats


class RepairWriter(ReasonWriter):
    """Reuse the parent parser, three branches and one-shot greedy grammar."""

    def __init__(self, package, widths, concepts):
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {a: i for i, a in enumerate(self.symbols) if i >= 2}
        self.slots = {
            slot: frozenset(items) for slot, items in package["options"].items()
        }
        self.net = Repairer(package, widths, concepts)
        self.net.load_state_dict(package["weights"])
        self.net.eval()


def optimize(net, data, rng, epochs, size, pilot):
    """Keep inherited weights on smaller updates while learning the new heads."""
    from .program_reason_fit import memory, peak_mb
    from .program_repair_data import batches

    net.train()
    groups = [[], [], []]
    for key, p in net.named_parameters():
        if p.requires_grad:
            group = (
                0
                if key.startswith("engine.")
                else 1
                if key.startswith("repair.")
                else 2
            )
            groups[group].append(p)
    rates = (0.004, 0.0035, 0.0035) if pilot else (0.00024, 0.0028, 0.00052)
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": rate}
            for params, rate in zip(groups, rates, strict=True)
        ],
        weight_decay=0.004,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00006)
    names = (
        "positions",
        "draft",
        "teacher_revision",
        "forks",
        "draft_forks",
        "revised_forks",
        "aligned",
        "detected",
        "first_errors",
        "draft_at_first",
        "revision_at_first",
        "located",
        "correct_arity",
        "type_fields",
        "correct_types",
        "typed_actions",
        "correct_actions",
    )
    for epoch in range(1, epochs + 1):
        t0 = monotonic()
        stats = torch.zeros(len(names), dtype=torch.long)
        cost = steps = 0
        for args in batches(data, rng, size, epoch, epochs):
            opt.zero_grad(set_to_none=True)
            loss, hits, extra = net.objective(*args, detailed=True)
            loss.backward()
            if epoch == 1 and not steps:
                gaps = [
                    name
                    for name, p in net.named_parameters()
                    if (p.grad is not None) != p.requires_grad
                ]
                if gaps:
                    raise ValueError(f"gradient coverage {gaps}")
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            stats += torch.cat((hits, extra))
            cost += float(loss.detach())
            steps += 1
        schedule.step()
        yield dict(
            epoch=epoch,
            loss=round(cost / steps, 6),
            programs=len(data["rows"]),
            **dict(zip(names, stats.tolist(), strict=True)),
            peak_mb=peak_mb(),
            peak_commit_mb=memory(),
            seconds=round(monotonic() - t0, 2),
        )
