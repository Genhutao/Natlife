"""CPU regression tests for ProgramN1's DirectML comparison path."""

import unittest
from functools import partial

import torch

from natlife.model import NatlifeConfig
from natlife.program_gpu import LIMIT, compare, decode, unrolled_step
from natlife.program_model import BOS, EOS, ProgramN1, vocabulary
from natlife.timeline import batch_text


class TestProgramGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        config = NatlifeConfig(
            vocab_size=22024, d_model=16, n_layers=1, expert_hidden=16, shared_hidden=16
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(915)
            cls.model = ProgramN1(vocabulary(["def f(a):\n    return a + 1"]), config, hidden=12).eval()

    @torch.no_grad()
    def test_writer_matches_native_for_both_layers(self):
        model = self.model
        gen = torch.Generator().manual_seed(42)
        code = torch.randn(3, model.writer.hidden_size, generator=gen)
        prev = torch.randint(0, len(model.words), (3, 9), generator=gen)
        nonzero = tuple(torch.randn(2, 3, 12, generator=gen) for _ in range(2))
        for state in (None, nonzero):
            reference, expected = model.write_tokens(code, prev, state)
            logits = []
            for token in prev.split(1, dim=1):
                step, state = unrolled_step(model, code, token, state)
                logits.append(step)
            trial = torch.cat(logits, dim=1)
            torch.testing.assert_close(trial, reference)
            torch.testing.assert_close(trial.argmax(-1), reference.argmax(-1))
            torch.testing.assert_close(state, expected)
        with self.assertRaises(ValueError):
            unrolled_step(model, code, prev)

    @torch.no_grad()
    def test_free_decode_matches_generate(self):
        model = self.model
        questions = ["数字求和", "字符串倒序输出"]
        code, _ = model.encode(*batch_text(questions))
        reference = decode(model.write_tokens, code, limit=17)
        trial = decode(partial(unrolled_step, model), code, limit=17)
        self.assertEqual(reference.tokens, trial.tokens)
        torch.testing.assert_close(reference.logits, trial.logits)
        torch.testing.assert_close(reference.hidden, trial.hidden)
        torch.testing.assert_close(reference.cells, trial.cells)
        actual = [
            ("".join(model.words[t] for t in row if t != EOS), row[-1] == EOS) for row in trial.tokens
        ]
        self.assertEqual(actual, model.generate(questions, limit=17))

    def test_replay_preserves_prefix_when_free_tokens_differ(self):
        def step(code, prev, state):
            first = prev[:, 0] == BOS
            logits = code.new_zeros(len(code), 1, 6)
            logits[:, 0, EOS] = (~first).float()
            logits[:, 0, 4] = first.float()
            logits[:, 0, 5] = first.float() * (1 + code[:, 0])
            h = prev[None].float()
            return logits, (h, h)

        cpu_code = torch.tensor([[-0.0001], [0.001]])
        gpu_code = cpu_code.abs()
        cpu = decode(step, cpu_code)
        mismatch, match = compare(["甲", "乙"], cpu_code, cpu, gpu_code, step)
        self.assertEqual(mismatch["cpu_ids"], [4, EOS])
        self.assertEqual(mismatch["gpu_ids"], [5, EOS])
        self.assertFalse(mismatch["passed"])
        self.assertEqual(mismatch["max_hidden_error"], 0)
        self.assertEqual(mismatch["max_cell_error"], 0)
        self.assertAlmostEqual(mismatch["max_logit_error"], 0.0002, places=6)
        self.assertTrue(match["passed"])

        # Matching token IDs cannot mask a large score error at the EOS step.
        cpu.logits[1, 1, 0] += 0.1
        _, drift = compare(["甲", "乙"], cpu_code, cpu, gpu_code, step)
        self.assertTrue(drift["same_tokens"])
        self.assertFalse(drift["passed"])

    def test_missing_eos_and_empty_output_fail(self):
        def step(code, prev, state):
            h = code[None]
            return code[:, None], (h, h)

        code = torch.eye(6)[[4, EOS]]
        cpu = decode(step, code)
        truncated, empty = compare(["甲", "乙"], code, cpu, code, step)
        self.assertEqual(truncated["prefix_steps"], LIMIT)
        self.assertFalse(truncated["gpu_eos"])
        self.assertFalse(truncated["passed"])
        self.assertEqual(empty["prefix_steps"], 1)
        self.assertFalse(empty["passed"])
        with self.assertRaises(ValueError):
            decode(step, code, limit=LIMIT + 1)


if __name__ == "__main__":
    unittest.main()
