"""Matrix-level properties; deterministic gate fixtures isolate storage from NLP."""

import unittest
from random import Random
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from natlife.native_pattern import HIDDEN, Evidence, exercise
from natlife.native_pattern_data import KINDS
from natlife.native_pattern_runtime import INTENTS, Pattern, date_feature
from natlife.native_pattern_transfer import transfer
from natlife.native_plastic import pack, unpack
from natlife.native_trace import DIM, STEPS, WRITE_SCALE


class Memory:
    def __init__(self, rng):
        self.W1_init = torch.randn(DIM, 1024, generator=rng) * 0.02
        self.W2_init = torch.randn(1024, DIM, generator=rng) * 0.02
        self.sync_live_from_init()

    def sync_live_from_init(self):
        self.live_W1 = self.W1_init.clone()
        self.live_W2 = self.W2_init.clone()


class StubGate:
    """Only these tests use a deterministic replacement for the fitted GRU."""

    empty = torch.zeros_like(unpack(torch.zeros(4, DIM)))

    def step(self, state, same, overlap, certainty):
        updated = state.clone()
        updated[:, 0] += (same > 0.9) & (overlap < 0.5)
        updated[:, 1] = same
        return updated

    def score(self, state, days):
        keep = days < torch.where(state[:, 0] > 1.5, 84, 5)
        return (torch.stack([state[:, 0] > 1.5, state[:, 1] > 0.9, keep], -1).float() - 0.5) * 20


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(61219)
        self.mem = Memory(self.rng)
        self.fw = SimpleNamespace(model=SimpleNamespace(blocks=[SimpleNamespace(memory=self.mem)]))
        self.rt = Pattern(self.fw, None, StubGate())
        self.key, self.other, self.d1, self.d2, self.d3 = F.normalize(
            torch.randn(5, DIM, generator=self.rng)
        )
        a, b = F.normalize(torch.randn(2, STEPS, DIM, generator=self.rng), dim=-1)
        self.a, self.b = pack(a) * WRITE_SCALE, pack(b) * WRITE_SCALE

    def add(self, date, value, mode="event", key=None):
        return self.rt.observe(self.key if key is None else key, date, value, 0.95, mode)

    def expect(self, value=None, *, last=False, key=None):
        k = self.key if key is None else key
        v, _ = self.rt.match(k, last)
        wanted = StubGate.empty if value is None else unpack(value / WRITE_SCALE)
        torch.testing.assert_close(v, wanted, rtol=0, atol=2e-5)

    def test_calendar_and_competing_outcomes(self):
        for _ in range(20):
            self.add(self.d1, self.a)
        self.expect()
        self.expect(self.a, last=True)
        self.add(self.d2, self.b)
        self.expect()
        self.add(self.d1, self.a)
        self.expect()
        self.add(self.d3, self.a)
        self.expect(self.a)
        self.add(self.d2, self.b)
        self.expect(self.a)
        self.expect(self.b, last=True)
        self.add(self.d3, self.b)
        self.expect()
        self.expect(self.b, last=True)

    def test_matrix_restore_distraction_and_age(self):
        self.add(self.d1, self.a)
        self.add(self.d2, self.a)
        self.add(self.d3, self.b, key=self.other)
        state = self.rt.snapshot()
        self.assertEqual(set(state), {"live_W1", "live_W2"})
        self.rt.reset()
        self.expect()
        self.rt = Pattern(self.fw, None, StubGate())
        self.rt.restore(state)
        self.expect(self.a)
        self.expect(self.b, last=True, key=self.other)
        self.rt.advance(24)
        self.expect(self.a)
        self.expect(last=True, key=self.other)
        self.rt.advance(156)
        self.expect()
        self.assertTrue(torch.equal(self.mem.live_W1, self.mem.W1_init))
        self.assertTrue(torch.equal(self.mem.live_W2, self.mem.W2_init))

    def test_replacement_deletion_and_no_cross_key_effect(self):
        for d in (self.d1, self.d2):
            self.add(d, self.a)
            self.add(d, self.a, key=self.other)
        self.add(self.d3, self.b, "replace")
        self.expect()
        self.expect(self.b, last=True)
        self.expect(self.a, key=self.other)
        self.add(self.d3, self.b, "withdraw")
        self.expect(last=True)
        self.expect(self.a, key=self.other)
        self.assertEqual(self.add(self.d1, self.a, "withdraw"), 0)

    def test_invalid_time_and_nonfinite_state_are_atomic(self):
        self.add(self.d1, self.a)
        before = self.rt.snapshot()
        bad = self.rt.snapshot()
        bad["live_W2"][1, 1] = float("nan")
        with self.assertRaises(ValueError):
            self.rt.restore(bad)
        for days in (None, False, 0.5, -1, 1_000_001):
            with self.assertRaises(ValueError):
                self.rt.advance(days)
        self.rt.advance(0)
        self.expect(self.a, last=True)
        for k, v in self.rt.snapshot().items():
            self.assertTrue(torch.equal(v, before[k]))

    def test_full_bank_preserves_competitors_when_possible(self):
        cols = self.rt.columns()
        cols[:, 0] = F.normalize(torch.randn(len(cols), DIM, generator=self.rng))
        cols[:, 3, 0] = 0
        cols[0:2, 3, 0] = 8
        self.assertEqual(self.rt.allocate(cols, [0]), 1)

    def test_temporal_head_is_differentiable(self):
        gate = Evidence()
        samples, days, targets = exercise(self.rng, batch=16, steps=11)
        self.assertEqual(tuple(targets.shape), (16, 11, 3))
        scores = gate.trajectory(samples, days)
        loss = F.binary_cross_entropy_with_logits(scores, targets)
        loss.backward()
        self.assertGreater(float(gate.update.weight_hh.grad.norm()), 0.0)
        self.assertGreater(float(gate.rank[0].weight.grad.norm()), 0.0)
        self.assertEqual(gate.update.hidden_size, HIDDEN)
        self.assertFalse(targets[:, 0, 0].any())
        self.assertLess(float(date_feature(self.d1) @ date_feature(self.d2)), 0.5)

    def test_transfer_supervision(self):
        self.assertEqual(KINDS, INTENTS)
        rng = Random(15477)
        counts = set()
        for _ in range(1800):
            t = transfer(rng)
            counts.add(t.intent)
            self.assertTrue(t.text)
            if t.intent in ("event", "replace"):
                i, j = t.spans[2]
                self.assertEqual(t.text[i - 1 : j], t.answer)
                for a, b in t.spans[3:5]:
                    self.assertTrue(t.text[a - 1 : b].isdigit())
            else:
                self.assertFalse(t.answer)
        self.assertEqual(counts, set(KINDS))


if __name__ == "__main__":
    unittest.main()
