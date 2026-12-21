"""Code-path tests. No generated or authored solutions are executed by the host."""

import ast
import unittest
from random import Random

import torch

from natlife.phase_program import PhaseProgram
from natlife.phase_train import edges
from natlife.program_model import BOS, CONFIG, EOS, lex, vocabulary
from natlife.program_provenance import Provenance, structural
from natlife.timeline import batch_text
from natlife.variety_corpus import equivalent_groups, paired_batch
from natlife.variety_program import VarietyProgram, alignment


class TrainingTests(unittest.TestCase):
    def test_provenance(self):
        source = "def solve(x):\n    a=x+1\n    return a"
        copy = "def solve(n):\n    b=n+1 # remark\n    return b"
        inventory = Provenance([("test", source, "fixture")])
        self.assertTrue(inventory.check("q", "wrapped", source)["exact"])
        same = inventory.check("q", "wrapped", copy)
        self.assertFalse(same["exact"])
        self.assertTrue(same["structure"])
        self.assertTrue(inventory.check("test", "wrapped", "pass")["overlap"])
        self.assertFalse(inventory.check("q", "prompt", copy.replace("+1", "+2"))["overlap"])
        self.assertIsNone(structural("def"))
        self.assertNotEqual(structural("x=max(values)"), structural("i=min(values)"))

    def test_edges_train_only(self):
        from types import SimpleNamespace as Row

        rows = [
            Row(
                heldout=False,
                second="suffix",
                source="def solve(x):\n    t=x" + op + "\n    return sum(t)",
            )
            for op in ("[::2]", "[1:]")
        ]
        self.assertGreater(edges(rows)["suffix"], 2)
        rows[1].heldout = True
        with self.assertRaises(ValueError):
            edges(rows)

    def test_rephrase_batches(self):
        items = [(f"{i}-{j}", f"def solve(x): return x+{i}", "a") for i in range(15) for j in range(3)]
        data = paired_batch(equivalent_groups(items), Random(133))
        self.assertEqual(5, len({s for q, s in data}))
        for x, y in zip(data[::2], data[1::2], strict=True):
            self.assertEqual(x[1], y[1])
            self.assertNotEqual(x[0], y[0])
        h = torch.eye(5).repeat_interleave(2, 0)
        self.assertLess(alignment(h), alignment(h.roll(1, 0)))
        with self.assertRaises(ValueError):
            alignment(h[:3])

    def test_five_tensors_and_autoregression(self):
        torch.manual_seed(991)
        inputs = batch_text(["输出一个数。", "不同长度的题。"])
        src = "def solve(x):\n    return x"
        ast.parse(src)
        words = vocabulary([src])
        ids = torch.tensor([[BOS, *[words.index(x) for x in lex(src)], EOS]] * 2)
        for model_class in (PhaseProgram, VarietyProgram):
            with self.subTest(model=model_class.__name__), torch.inference_mode():
                model = model_class(words, CONFIG, 48).eval()
                memory, _ = model.encode(*inputs)
                self.assertEqual(len(memory), 5)
                full, _ = model.write_tokens(memory, ids[:, :3])
                part, state = model.write_tokens(memory, ids[:, :2])
                next_one, _ = model.write_tokens(memory, ids[:, 2:3], state)
                self.assertTrue(torch.allclose(full, torch.cat([part, next_one], 1), atol=1e-5))
                self.assertEqual(memory[-1].shape, (2, 3, 48))
                dropped, _, _ = model.read_parts(*inputs, ablate="sections")
                self.assertEqual(float(dropped[-1].abs().sum()), 0)
