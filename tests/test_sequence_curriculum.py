"""Fast structural and oracle checks for the sequence curriculum."""

import ast
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

# Keep these tests usable without the package's optional ML dependencies.
_MODULE_DIR = str(Path(__file__).resolve().parents[1] / "natlife")
with patch.object(sys, "path", [_MODULE_DIR, *sys.path]):
    import sequence_curriculum as seq


class SequenceCurriculumTests(unittest.TestCase):
    def test_contract(self):
        parameters = {
            "seq_chain": ["a", "w"],
            "seq_path": ["a", "w", "k"],
            "seq_align": ["s", "t", "w"],
            "seq_embed": ["s", "t", "w"],
        }
        questions = set()
        for held, count in ((False, 160), (True, 40)):
            sources = Counter()
            for question, code, family in seq.samples(held_out=held):
                self.assertNotIn(question, questions)
                questions.add(question)
                self.assertLessEqual(len(question), 170)
                self.assertIn("时间", question)
                self.assertIn("返回0", question)
                self.assertTrue(code.startswith("def solve("))
                if code not in sources:
                    (function,) = ast.parse(code).body
                    self.assertIsInstance(function, ast.FunctionDef)
                    self.assertEqual([p.arg for p in function.args.args], parameters[family])
                sources[code] += 1
            self.assertEqual(len(sources), count)
            self.assertEqual(set(sources.values()), {4})

    def test_pair_holdout(self):
        train, held = [{seq._TASKS[code] for _, code, _ in seq.samples(flag)} for flag in (False, True)]
        self.assertTrue(train.isdisjoint(held))
        train_pairs = {(t.rule, t.score) for t in train}
        held_pairs = {(t.rule, t.score) for t in held}
        self.assertTrue(train_pairs.isdisjoint(held_pairs))
        for family in {t.family for t in held}:
            for goal in ("min", "max"):
                for split, size in ((train, 20), (held, 5)):
                    tasks = [t for t in split if t.family == family and t.goal == goal]
                    self.assertEqual(len(tasks), size)
                    self.assertEqual({t.rule for t in tasks}, set(range(5)))
                    self.assertEqual({t.score for t in tasks}, set(range(5)))

    def test_examples_discriminate_solutions(self):
        signatures = defaultdict(set)
        for code, task in seq._TASKS.items():
            cases = seq.examples(code)
            self.assertGreaterEqual(len(cases), 16)
            for args, expected in cases:
                self.assertIsInstance(args, list)
                self.assertIsInstance(expected, int)
            signatures[task.family].add(tuple(result for _, result in cases))
        self.assertEqual([len(group) for group in signatures.values()], [50] * 4)

    def test_empty_optional_and_required_choices(self):
        def answer(family, inputs):
            source = seq._program(seq._Task(family, 0, 0, "max"))
            return next(value for args, value in seq.examples(source) if args == inputs)

        self.assertEqual(answer("seq_chain", [[], []]), 0)
        self.assertEqual(answer("seq_chain", [[0], [-9]]), -9)
        self.assertEqual(answer("seq_path", [[2, 2], [2, -7], 1]), 0)
        self.assertEqual(answer("seq_path", [[0], [-9], 1]), -9)
        self.assertEqual(answer("seq_align", ["a", "a", [-99]]), 0)
        self.assertEqual(answer("seq_embed", ["a", "a", [-99]]), -99)
        self.assertEqual(answer("seq_embed", ["a", "aa", [7]]), 0)

    def test_seed_and_unknown_source(self):
        for family in seq._STEMS:
            source = seq._program(seq._Task(family, 3, 4, "min"))
            self.assertEqual(seq.examples(source), seq.examples(source, seed=412))
            self.assertNotEqual(seq.examples(source), seq.examples(source, seed=413))
        with self.assertRaises(ValueError):
            seq.examples("def solve():\n    raise AssertionError")


if __name__ == "__main__":
    unittest.main()
