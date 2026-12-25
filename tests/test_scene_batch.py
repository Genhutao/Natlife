"""Per-turn masking, causality and mixed-scene loss checks, no external weights."""

from unittest import TestCase

import torch
from torch import nn

from natlife.continual import answer_loss
from natlife.scene_batch import merge, project, scene_loss


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(24, 5)
        self.lm_head = nn.Linear(5, 24)

    def forward(self, x, *, use_live_memory):
        if use_live_memory:
            raise AssertionError
        return {"logits": self.lm_head(self.embedding(x).cumsum(1))}


class ParallelTurns(TestCase):
    # 1 BOS, 2 user, 3 assistant, 4 SEP, 5 EOS
    a = ([1, 2, 10, 3], [11, 12, 5])
    b = ([1, 2, 10, 3, 11, 12, 4, 2, 13, 3], [14, 5])
    c = ([1, 2, 16, 3], [17, 18, 19, 5])

    def test_preserve_separator_and_end_targets(self):
        row = merge([self.b, self.a])
        self.assertEqual(row.tokens, (*self.b[0], 14))
        self.assertEqual(row.targets, (11, 12, 5, 14, 5))
        self.assertEqual(row.columns, (3, 4, 5, 9, 10))
        self.assertEqual(merge([self.b]).columns, (9, 10))

    def test_invalid_history(self):
        for bad in [
            [],
            [self.a, self.a],
            [self.c, self.b],
            [(self.a[0], [11, 12, 4]), self.b],
            [([], [])],
        ]:
            with self.assertRaises(ValueError):
                merge(bad)

    def test_independent_loss_and_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(106)
            model = Causal().double()
        reference = answer_loss(model, [self.a, self.b, self.c], 0)
        base = torch.autograd.grad(reference, tuple(model.parameters()))
        rows = [merge([self.a, self.b]), merge([self.c])]
        loss = scene_loss(model, rows, 0)
        torch.testing.assert_close(reference, loss, rtol=0, atol=1e-12)
        for x, y in zip(base, torch.autograd.grad(loss, tuple(model.parameters())), strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
        self.assertFalse(model.lm_head._forward_pre_hooks)
        changed = merge([self.a, ([*self.b[0][:-2], 22, 3], [23, 5])])
        torch.testing.assert_close(project(model, rows, 0)[:3], project(model, [changed], 0)[:3])

    def test_training_recomputation(self):
        model = Causal()
        model.gradient_checkpointing = True
        with self.assertRaises(ValueError):
            project(model, [merge([self.a])], 0)
