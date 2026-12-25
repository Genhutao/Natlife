from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from natlife.adhara_lora import attach_lora
from natlife.joint_fit import DIRECT_WRITER, continuation, recall_loss
from natlife.native_train import episodic_loss


def tiny():
    from neural.config import NeuralBrainConfig
    from neural.model import AdharaNeuralBrain

    cfg = NeuralBrainConfig(
        vocab_size=264,
        d_model=24,
        n_heads=3,
        n_kv_heads=1,
        n_layers=2,
        ffn_mult=2.0,
        max_seq_len=48,
        local_window_size=5,
        dropout=0.0,
        memory_dim=8,
        memory_hidden=16,
        memory_chunk_size=3,
        memory_init_std=0.1,
        tie_embeddings=False,
    )
    model = AdharaNeuralBrain(cfg).eval()
    params = attach_lora(model, r=4, alpha=8)
    with torch.no_grad():
        for p in params:
            p.normal_(std=0.07)
    return model, params


class RecallLossTest(TestCase):
    def test_same_answer_and_gradients_including_writes(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1818)
            model, params = tiny()
            rows = (
                (
                    [1, 51, 33, 18, 123, 2],
                    [1, 88, 71, 22, 2],
                    [1, 100, 101, 103, 104, 109, 2],
                    [1, 31, 24, 21, 2],
                ),
                [1, 20, 27, 11, 8],
                [75, 73, 2],
            )
            rival = [75, 68, 2]
            before = tuple(x.clone() for x in model.buffers())
            direct, dm = episodic_loss(model, rows, rival)
            g = torch.autograd.grad(direct, params, allow_unused=True)
            old, om = recall_loss(model, rows, rival)
            rg = torch.autograd.grad(old, params, allow_unused=True)
            torch.testing.assert_close(direct, old, atol=0.0, rtol=0.0)
            self.assertEqual(dm, om)
            for a, b in zip(g, rg, strict=True):
                torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)
            self.assertTrue(
                any(
                    "memory.k_proj" in name and v is not None and v.abs().max() > 0
                    for (name, _), v in zip(
                        ((n, p) for n, p in model.named_parameters() if p.requires_grad), rg, strict=True
                    )
                )
            )
            self.assertFalse(
                model.training or model.gradient_checkpointing or model.lm_head._forward_pre_hooks
            )
            for a, b in zip(before, model.buffers(), strict=True):
                torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
            with self.assertRaises(StopIteration):
                recall_loss(model, rows, rows[-1])
            self.assertFalse(model.training or model.gradient_checkpointing)

    def test_legacy_only_exact_code_and_recompute_boundary(self):
        with TemporaryDirectory() as d:
            state = Path(d) / "step.pt"
            spec = dict(rank=224, code={"natlife/joint_fit.py": "current", "base": "fixed"})
            new = dict(spec, recall_recompute_from=0)
            self.assertEqual(continuation(state, spec), (new, new))
            prior = dict(rank=224, code={"natlife/joint_fit.py": DIRECT_WRITER, "base": "fixed"})
            torch.save(dict(spec=prior, trace=[1, 2]), state)
            previous, current = continuation(state, spec)
            self.assertEqual(previous, prior)
            self.assertEqual(current, dict(new, recall_recompute_from=2, direct_writer=DIRECT_WRITER))
            with self.assertRaises(ValueError):
                continuation(state, dict(spec, rank=223))
            with self.assertRaises(ValueError):
                continuation(
                    state, dict(spec, code={"natlife/joint_fit.py": "current", "base": "changed"})
                )
            torch.save(dict(spec=current, trace=[1, 2, 3]), state)
            self.assertEqual(continuation(state, spec), (current, current))
            torch.save(dict(spec=current, trace=[1]), state)
            with self.assertRaises(ValueError):
                continuation(state, spec)
