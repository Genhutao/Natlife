"""Predict independent procedure components and attend to them as writing progresses.

The decoder sees only the natural language statement. Program boundaries and
shared-part labels are auxiliary supervision, never inputs to generation.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .plan_program import MAX_ARGS, PlanningProgram, separation
from .program_model import PAD, UNK


class PhaseProgram(PlanningProgram):
    def __init__(self, words, config, hidden):
        super().__init__(words, config, hidden)
        d = hidden
        self.sections = nn.Linear(d, 3)
        self.compose = nn.Sequential(
            nn.Linear(2 * d, d * 2), nn.SiLU(), nn.Linear(d * 2, d), nn.LayerNorm(d)
        )
        self.progress = nn.Sequential(nn.Linear(d * 2, d), nn.SiLU(), nn.Linear(d, 3))
        self.pieces = nn.ModuleList(
            nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(3)
        )
        self.merge_sections = nn.Sequential(
            nn.Linear(2 * d, d * 2), nn.SiLU(), nn.Linear(d * 2, len(words))
        )
        nn.init.zeros_(self.merge_sections[-1].weight)
        nn.init.zeros_(self.merge_sections[-1].bias)
        self.arity = nn.Linear(d, MAX_ARGS)
        self.use = nn.Linear(d, len(words))

    def read_parts(self, ids, lengths, ablate=""):
        (z, k, v, valid), aux, sketch = self.planning(ids, lengths)
        att = self.sections(k).masked_fill(~valid[:, :, None], -1e4).transpose(1, 2).softmax(-1)
        local = att @ v
        vec = self.compose(torch.cat((local, z[:, None].expand_as(local)), -1))
        sections = torch.stack([self.pieces[i](vec[:, i]) for i in range(3)], 1)
        if ablate == "sections":
            sections = sections * 0
        if ablate == "uniform":
            sections = sections.mean(1, keepdim=True).expand_as(sections)
        return (z, k, v, valid, sections), aux, sketch

    def encode(self, ids, lengths):
        memory, aux, _ = self.read_parts(ids, lengths)
        return memory, aux

    def phase(self, h, sections):
        return self.progress(torch.cat((h, sections[:, 0:1].expand_as(h)), -1))

    def project_context(self, h, key, value, valid, sections):
        base = super().project_context(h, key, value, valid)
        assignment = self.phase(h, sections).softmax(-1)
        return base + self.merge_sections(torch.cat((h, assignment @ sections), -1))

    def lesson(
        self,
        ids,
        lengths,
        outputs,
        plans,
        stages,
        part_heads=None,
        part_labels=None,
        *,
        consistency=None,
    ):
        (z, k, v, valid, sections), aux, sketch = self.read_parts(ids, lengths)
        paired = part_heads is not None
        prev = outputs[:, :-1]
        truth = outputs[:, 1:]
        noise = torch.rand_like(prev, dtype=torch.float)
        if paired:
            noise = noise[::2].repeat_interleave(2, 0)
        prev = prev.masked_fill((prev >= 4) & (noise < 0.092), UNK)
        x = torch.cat(
            (
                self.lexemes(prev),
                F.dropout(z, 0.05, self.training)[:, None].expand(-1, prev.size(1), -1),
            ),
            -1,
        )
        h, _ = self.writer(x)
        selectors = self.phase(h, sections)
        logits = self.project_context(h, k, v, valid, sections)
        valid = truth.ne(PAD)
        target = stages.masked_fill(~valid, -1)
        phase_loss = F.cross_entropy(selectors.transpose(1, 2), target, ignore_index=-1)
        loss = (
            F.cross_entropy(logits.transpose(1, 2), truth, ignore_index=PAD)
            + 0.10 * phase_loss
            + 0.003 * aux
        )
        # A general procedure has one section. Paired examples additionally predict
        # both operator identities without seeing their identifiers.
        if paired:
            loss = loss + 0.14 * separation(logits, truth)
            for ix, head in enumerate(part_heads):
                loss = loss + 0.12 * F.cross_entropy(head(sections[:, ix + 1]), part_labels[:, ix])
        if consistency is not None:
            loss = loss + 0.09 * consistency(z) + 0.035 * consistency(sections[:, 0])
        for slot in (1, 2) if paired else (0,):
            relevant = truth.masked_fill(target != slot, PAD)
            bow = torch.zeros_like(logits[:, 0]).scatter(1, relevant, 1.0)
            loss = loss + 0.10 * F.binary_cross_entropy_with_logits(
                self.use(sections[:, slot]), bow, pos_weight=bow.new_full((1,), 7.0)
            )
        count = plans[:, 0]
        lexical = plans[:, 1:].float()
        loss = loss + 0.06 * (
            F.cross_entropy(self.arity(sections[:, 0]), count)
            + F.cross_entropy(sketch[:, :MAX_ARGS], count)
        )
        loss = loss + 0.21 * F.binary_cross_entropy_with_logits(
            sketch[:, MAX_ARGS:], lexical, pos_weight=lexical.new_full((1,), 9.0)
        )
        if getattr(self, "learn_presence", False):
            presence = torch.zeros_like(logits[:, 0]).scatter(1, truth, 1.0)
            loss = loss + 0.10 * F.binary_cross_entropy_with_logits(
                self.presence(z)[:, 4:], presence[:, 4:], pos_weight=z.new_full((1,), 6.0)
            )
        with torch.no_grad():
            exact = int(((logits.argmax(-1) == truth) | ~valid).all(1).sum())
            spots = int(((selectors.argmax(-1) == target) | ~valid).all(1).sum())
        return loss, exact, spots

    def checkpoint(self):
        return dict(super().checkpoint(), architecture="phases-v1")
