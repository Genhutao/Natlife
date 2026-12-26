from unittest import TestCase

import torch

from natlife.adhara_lora import attach_lora
from natlife.cue_course import TRAIN_SEED, extras, interventions
from natlife.cue_dialogues import TOPICS
from natlife.cue_fit import prior, relative_loss
from natlife.joint_fit import recall_loss
from natlife.native_train import groups_for
from natlife.visit_eval import key, suite


class CueCourseTest(TestCase):
    def test_only_one_change(self):
        seen = {key(t) for _, p in suite(273176, 2) for t in p}
        rows = list(interventions(TRAIN_SEED))
        self.assertEqual(len(rows), 36 * len(TOPICS))
        self.assertEqual(rows, list(interventions(TRAIN_SEED)))
        for _, p in rows:
            x, y = p.text()["dialogues"]
            self.assertEqual(x[0]["a"], y[0]["a"])
            self.assertEqual(x[1:-1], y[1:-1])
            self.assertEqual(x[-1]["u"], y[-1]["u"])
            self.assertNotEqual(x[-1]["a"], y[-1]["a"])
            a, b = p.episodes()
            self.assertGreaterEqual(len(a.events), 2)
            self.assertNotEqual(a.events[0], b.events[0])
            self.assertEqual(a.events[1:], b.events[1:])
            self.assertEqual(a.question, b.question)
            self.assertNotEqual(a.answer, b.answer)
            for t in (a, b):
                self.assertNotIn(key(t), seen)
                seen.add(key(t))

    def test_do_not_train_filler(self):
        from natlife.model import load_bytebpe_tokenizer

        tok = load_bytebpe_tokenizer()
        lessons, meta = extras(tok, TRAIN_SEED, 2, 1)
        self.assertEqual(meta["unique_histories"], 4 * len(TOPICS))
        self.assertEqual(len(lessons), 3 * len(TOPICS))
        for batch in lessons:
            a, b = batch.inputs
            if batch.kind == "links":
                self.assertEqual(a[1], b[1])
                self.assertNotEqual(a[0], b[0])
                continue
            self.assertEqual((len(a.lengths), len(b.lengths)), (1, 1))
            i, j, m, n = batch.contrast[0]
            self.assertEqual(a.targets[i], m)
            self.assertEqual(b.targets[j - len(a.targets)], n)
            self.assertEqual(a.targets[:i], b.targets[: j - len(a.targets)])
            self.assertNotEqual(m, n)

    def test_neutral_prefix_and_write_gradients(self):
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
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            model = AdharaNeuralBrain(cfg).eval()
            attach_lora(model, r=4, alpha=8)
            q, t, x = [1, 45, 36, 11], [67, 89, 45, 2], [67, 88, 2]
            item = (([1, 72, 22, 2], [1, 33, 25, 2]), q, t)
            before = tuple(a.clone() for a in model.buffers())
            blank = prior(model, q, t, x, 1)
            self.assertFalse(blank.requires_grad)
            self.assertEqual(blank, -prior(model, q, x, t, 1))
            base, score = recall_loss(model, item, x)
            improved, live = relative_loss(model, item, x)
            self.assertEqual(score, live)
            torch.testing.assert_close(
                improved, base + 0.62 * torch.nn.functional.softplus(1.1 - (score - blank))
            )
            (improved - base).backward()
            for params in groups_for(model).values():
                self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in params))
            self.assertFalse(model.lm_head._forward_pre_hooks or model.lm_head._forward_hooks)
            self.assertFalse(model.training or model.gradient_checkpointing)
            for a, b in zip(before, model.buffers(), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
