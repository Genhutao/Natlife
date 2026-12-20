import ast
import sys
import unittest
from collections import Counter, defaultdict
from pathlib import Path

# Import the standalone generator without loading the package's ML stack.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "natlife"))
try:
    import window_curriculum as wc
finally:
    sys.path.pop(0)


class WindowCurriculumTests(unittest.TestCase):
    def test_prompts_and_programs(self):
        signatures = {
            "window_prefix": ["a", "lo", "hi", "k"],
            "window_spread": ["a", "k"],
            "window_pivot": ["a", "w", "k"],
        }
        seen_prompts, seen_code = set(), set()
        for held, count in ((False, 128), (True, 32)):
            copies = Counter()
            for question, code, family in wc.samples(held):
                self.assertNotIn(question, seen_prompts)
                seen_prompts.add(question)
                self.assertLessEqual(len(question), 170)
                self.assertIn("O(n)", question)
                self.assertNotIn(code, seen_code)
                if not copies[code]:
                    self.assertTrue(code.startswith("def solve("))
                    (function,) = ast.parse(code).body
                    self.assertEqual([p.arg for p in function.args.args], signatures[family])
                copies[code] += 1
            self.assertEqual(len(copies), count)
            self.assertEqual(set(copies.values()), {4})
            seen_code.update(copies)
        self.assertEqual(set(wc._catalog()), seen_code)

    def test_combinations_are_held_out_but_individual_choices_are_seen(self):
        axes = {"window_prefix": (0, 3), "window_spread": (0, 2), "window_pivot": (1, 2, 3)}
        for family, indices in axes.items():
            choices = [set(), set()]
            combinations = [set(), set()]
            for name, spec, held in wc._specs():
                if name == family:
                    choices[held].update(enumerate(spec))
                    combinations[held].add(tuple(spec[i] for i in indices))
            self.assertTrue(choices[1])
            self.assertTrue(choices[1] <= choices[0])
            self.assertTrue(combinations[0].isdisjoint(combinations[1]))

    def test_cases_and_distinguishing_boundaries(self):
        signatures = defaultdict(set)
        for code, (family, _) in wc._catalog().items():
            cases = wc.examples(code)
            self.assertEqual(len(cases), 32)
            self.assertIsInstance(cases[0][0], list)
            self.assertEqual(cases[0][0][0], [])
            self.assertEqual(cases, wc.examples(code, seed=412))
            self.assertNotEqual(cases, wc.examples(code, seed=413))
            # Even without random inputs, all variants have distinct results.
            results = tuple(tuple(y) if isinstance(y, list) else y for _, y in cases[:16])
            self.assertNotIn(results, signatures[family])
            signatures[family].add(results)
        with self.assertRaises(ValueError):
            wc.examples("def solve(a):\n    return a\n")

    def test_reference_boundaries(self):
        # At right endpoint 1 the one- and two-element sums are 1 and 0.
        for kind, expected in (("max", 1), ("min", -1)):
            spec = ("vote", kind, ">", "first")
            self.assertEqual(wc._prefix_answer(spec, [-1, 1], 1, 2, 0), expected)
        for op, expected in (("<", 0), ("<=", 10)):
            spec = ("abs", op, "total")
            self.assertEqual(wc._spread_answer(spec, [-2, 2, -2], 0), expected)
        for tie, expected in (("first", []), ("last", [0])):
            spec = ("max", tie, "left", ">=", "list")
            self.assertEqual(wc._pivot_answer(spec, [3, 1, 3], 3, 4), expected)


if __name__ == "__main__":
    unittest.main()
