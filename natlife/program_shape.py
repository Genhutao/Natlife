"""A question-only, shape-conditioned AST generator.

The parent policy keeps its original ordered-course branch. In parallel, a
multilabel reader sees every training family, predicts a soft shape and exposes
independently addressable argument slots. All three residual paths start at
zero, so adding a fresh branch preserves the parent exactly. Neither teacher
shapes nor examples nor a list of complete programs are inference inputs.
"""

from __future__ import annotations

import re

import torch
from torch import nn
from torch.nn import functional as F

from .order_concepts import ConceptReader
from .program_binder import EMBED, SUMMARY, Writer
from .program_binder_factors import FactoredBinder
from .program_shape_labels import ARGUMENTS, WIDTHS

SLOT = 40


def positive_weights(labels):
    positives = labels.gt(0).sum(0)
    negatives = labels.eq(0).sum(0)
    return (negatives / positives.clamp_min(1)).sqrt().clamp(1, 8)


def shape_loss(logits, truth, positive):
    """Average over observations per example, ignoring all unknown facts."""
    valid = truth.ge(0)
    bce = F.binary_cross_entropy_with_logits(
        logits, truth.clamp_min(0), pos_weight=positive, reduction="none"
    )
    return ((bce * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()


def zero_layer(inputs, outputs):
    layer = nn.Linear(inputs, outputs, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class ShapeChannel(nn.Module):
    def __init__(self, words, symbols):
        super().__init__()
        self.reader = ConceptReader(words, [range(w) for w in WIDTHS])
        self.summary = nn.Sequential(
            nn.Linear(sum(WIDTHS), 96), nn.SiLU(), zero_layer(96, SUMMARY)
        )
        self.argument = nn.Linear(WIDTHS[1], SLOT)
        self.other = nn.ModuleList(
            nn.Linear(n, SLOT) for n in (WIDTHS[0], *WIDTHS[ARGUMENTS + 1 :])
        )
        self.position = nn.Parameter(torch.randn(len(WIDTHS), SLOT) * 0.09)
        self.norm = nn.LayerNorm(SLOT)
        self.key = nn.Linear(SLOT, SLOT, bias=False)
        self.query = nn.Linear(EMBED + 24 + 12 * 2, SLOT)
        self.emit = zero_layer(SLOT, len(symbols))
        self.bind = zero_layer(SLOT, 2 * SLOT)
        ids, columns = [], []
        for index, act in enumerate(symbols):
            if act and act[0] in ("load", "write"):
                match = re.fullmatch(r"a0_(\d+)", act[1])
                if match and (slot := int(match[1])) < ARGUMENTS:
                    ids.append(index)
                    columns.append(slot + ARGUMENTS * int(act[0] == "write"))
        self.register_buffer(
            "formal_ids", torch.tensor(ids, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "formal_columns", torch.tensor(columns, dtype=torch.long), persistent=False
        )

    def read(self, chars):
        return torch.cat(self.reader(chars), dim=-1)

    def condition(self, summary, logits):
        # A continuous bottleneck shared by every algorithm. No support classifier.
        parts = logits.sigmoid().split(WIDTHS, dim=-1)
        # Missing arguments have no role supervision. Downweight their own private
        # features by predicted presence, leaving all other slots independent.
        raw = torch.stack(parts[1 : ARGUMENTS + 1], dim=1)
        present = raw[:, :, :1]
        roles = torch.cat((present, raw[:, :, 1:] * present), dim=-1)
        arguments = self.argument(roles)
        global_info = (parts[0], *parts[ARGUMENTS + 1 :])
        others = torch.stack(
            [f(x) for f, x in zip(self.other, global_info, strict=True)], dim=1
        )
        memory = self.norm(torch.cat((arguments, others), dim=1) + self.position)
        memory = torch.cat(
            (memory[:, :ARGUMENTS] * present, memory[:, ARGUMENTS:]), dim=1
        )
        probabilities = torch.cat(
            (parts[0], roles.flatten(1), *parts[ARGUMENTS + 1 :]), dim=1
        )
        revised = summary + self.summary(probabilities)
        # Flatten into the summary to preserve Binder's batched state API, including text ablations.
        return torch.cat((revised, memory.flatten(1)), dim=1)

    def residual(self, encoded, context, binding, attention):
        memory = encoded[:, SUMMARY:].reshape(len(context), len(WIDTHS), SLOT)
        q = self.query(context)
        if attention:
            score = (q @ self.key(memory).transpose(1, 2)) * SLOT**-0.5
            focus = score.softmax(-1) @ memory
            logits = self.emit(q.sigmoid() * focus)
        else:
            logits = q.new_zeros((*q.shape[:2], self.emit.out_features))
        if binding and self.formal_ids.numel():
            # Score each visible formal by its own predicted role and the current AST context.
            read, write = self.bind(q).chunk(2, dim=-1)
            params = memory[:, :ARGUMENTS].transpose(1, 2)
            scores = torch.cat((read @ params, write @ params), dim=-1) * SLOT**-0.5
            logits = logits.index_add(
                -1, self.formal_ids, scores.index_select(-1, self.formal_columns)
            )
        return logits


class ShapeBinder(FactoredBinder):
    def __init__(self, spec, widths):
        super().__init__(
            len(spec["vocab"]) + 2,
            len(spec["tags"]) + 1,
            spec["symbols"],
            spec["edges"],
            widths,
        )
        self.shape = ShapeChannel(len(spec["vocab"]) + 2, spec["symbols"])
        self.use_shapes = True

    def initialize_parent(self, weights):
        missing, extra = self.load_state_dict(weights, strict=False)
        expected = {"shape." + key for key in self.shape.state_dict()}
        if set(missing) != expected or extra:
            raise ValueError("incompatible parent state")
        # Start from its learned local text features. The two readers then have separate weights.
        for key in ("letters", "local", "phrase"):
            getattr(self.shape.reader, key).load_state_dict(
                getattr(self.reader, key).state_dict()
            )

    def _read(self, inputs):
        summary, keys, values, padding = super().encode(inputs)
        logits = None
        if self.use_shapes:
            logits = self.shape.read(inputs[:, :, 0])
            summary = self.shape.condition(summary, logits)
        return (summary, keys, values, padding), logits

    def encode(self, inputs):
        return self._read(inputs)[0]

    def _decode(
        self, enc, states, hidden=None, *, scope=True, attention=True, binding=True
    ):
        summary = enc[0][:, :SUMMARY]
        logits, last = super().forward(
            (summary, *enc[1:]),
            states,
            hidden,
            scope=scope,
            attention=attention,
            binding=binding,
        )
        correction = None
        if self.use_shapes:
            prev, field, stmt, expr = states[:, :, :4].unbind(-1)
            parents = torch.cat((self.parent(stmt), self.parent(expr)), -1)
            if not scope:
                parents = torch.zeros_like(parents)
            context = torch.cat((self.prev(prev), self.field(field), parents), dim=-1)
            correction = self.shape.residual(enc[0], context, binding, attention)
            logits = logits + 2 * (correction / 2).tanh()
        return logits, last, correction

    def forward(
        self, enc, states, hidden=None, *, scope=True, attention=True, binding=True
    ):
        logits, last, _ = self._decode(
            enc, states, hidden, scope=scope, attention=attention, binding=binding
        )
        return logits, last

    def loss(self, primary, paired, states, targets, weights, edges, edge_weights):
        """Keep the original Binder stream compatible even without shape annotations."""
        if not self.use_shapes:
            return super().loss(
                primary, paired, states, targets, weights, edges, edge_weights
            )
        unknown = edges.new_full((len(edges), sum(WIDTHS)), -1)
        loss, counts, _ = self.joint_loss(
            primary,
            paired,
            states,
            targets,
            weights,
            torch.cat((edges, unknown), dim=1),
            edge_weights,
            positive=positive_weights(unknown),
        )
        return loss, counts

    def joint_loss(
        self,
        primary,
        paired,
        states,
        targets,
        weights,
        labels,
        edge_weights,
        *,
        positive,
    ):
        """Both views must predict the training shape. The decoder sees predictions only."""
        if not self.use_shapes:
            raise ValueError("shape branch is disabled")
        edges, truth = labels.split((len(edge_weights), sum(WIDTHS)), dim=1)
        enc, estimates = self._read(torch.cat((primary, paired)))
        n = len(primary)
        z = enc[0][:, :SUMMARY]
        structural = shape_loss(estimates, truth.repeat(2, 1), positive)
        aux = (
            F.binary_cross_entropy_with_logits(
                self.edges(z), edges.repeat(2, 1), pos_weight=edge_weights
            )
            if edges.numel()
            else z.sum() * 0
        )
        paired_cost = 1 - F.cosine_similarity(z[:n], z[n:]).mean()
        logits, _, correction = self._decode(tuple(x[:n] for x in enc), states)
        cost = F.cross_entropy(
            logits.transpose(1, 2), targets, reduction="none", ignore_index=0
        )
        objective = (cost * weights).sum() / weights.sum()
        # The pretrained writer is already near saturation on the teaching set.
        # At real prefix forks ask the branch itself to predict the action, even
        # when the parent's logit margin would otherwise hide the gradient.
        forks = weights.gt(1)
        fork_cost = (
            F.cross_entropy(correction[forks], targets[forks])
            if forks.any()
            else logits.new_zeros(())
        )
        loss = (
            objective
            + 0.22 * aux
            + 0.08 * paired_cost
            + 0.35 * structural
            + 0.035 * fork_cost
        )
        with torch.no_grad():
            hit = logits.argmax(-1).eq(targets)
            counts = torch.stack(
                (
                    (hit & targets.ne(0)).sum(),
                    targets.ne(0).sum(),
                    (hit & weights.gt(1)).sum(),
                    weights.gt(1).sum(),
                )
            )
        return loss, counts, structural.detach()


class ShapeWriter(Writer):
    def __init__(self, package, widths, *, use_shapes=True):
        self.vocab = package["vocab"]
        self.tags = package["tags"]
        self.symbols = package["symbols"]
        self.actions = {act: i for i, act in enumerate(self.symbols) if i >= 2}
        self.slots = {k: frozenset(v) for k, v in package["options"].items()}
        self.net = ShapeBinder(package, widths)
        self.net.load_state_dict(package["weights"])
        self.net.use_shapes = use_shapes
        self.net.eval()

    def generate(self, questions, **options):
        results = super().generate(questions, **options)
        for row in results:
            row["diag"]["mode"] = (
                "program_shape" if self.net.use_shapes else "program_shape_disabled"
            )
        return results
