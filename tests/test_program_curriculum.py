"""Check handwritten curriculum references without importing the model runtime."""

import ast
import inspect
import runpy
import unittest
from pathlib import Path

curriculum = runpy.run_path(str(Path(__file__).resolve().parents[1] / "natlife/program_curriculum.py"))


class CurriculumTests(unittest.TestCase):
    def test_samples(self):
        rows = list(curriculum["samples"]())
        self.assertGreaterEqual(len({code for _, code, _ in rows}), 40)
        self.assertEqual(len({prompt for prompt, _, _ in rows}), len(rows))
        for _, _, _, _, fn in curriculum["_PROBLEMS"]:
            sig = "solve" + str(inspect.signature(fn))
            self.assertGreaterEqual(sum(sig in p for p, _, _ in rows), 6)
        for prompt, code, family in rows:
            self.assertTrue(family)
            self.assertIn("O(", prompt)
            (node,) = ast.parse(code).body
            self.assertIsInstance(node, ast.FunctionDef)
            self.assertEqual(node.name, "solve")
            self.assertFalse(node.decorator_list)
            self.assertIn(code.splitlines()[0][4:-1], prompt)
            compile(code, "<curriculum>", "exec")

    def test_reference_examples(self):
        cases = {
            "finish_time": [(([2, 5, 3], [(0, 2), (1, 2)]), 8), (([1], [(0, 0)]), -1), (([], []), 0)],
            "terminating_nodes": [(([[1], [0, 2], [], [2], [4]],), [2, 3]), (([],), [])],
            "two_groups": [((4, [(1, 2), (2, 3), (1, 3)]), False), ((3, [(0, 1)]), True)],
            "travel_times": [
                ((4, [(0, 1, 5), (0, 2, 0), (2, 1, 2)], 0), [0, 2, 0, -1]),
                ((1, [], 0), [0]),
            ],
            "tree_totals": [((4, [(0, 1), (1, 2), (1, 3)]), [5, 3, 5, 5]), ((1, []), [0])],
            "ending_lengths": [(([2, 2, 3, 1, 2],), [1, 2, 3, 1, 3]), (([],), [])],
            "arithmetic_runs": [(([5, 4, 3, 2, 2, 2],), 4), (([1, 1],), 0)],
            "repair_length": [(([1, 3, 3, 2, 4],), 3), (([],), 0), (([2, 2],), 0)],
            "largest_product": [(([-2, 3, -4, 0, -7],), 24), (([-8],), -8)],
            "balanced_run": [(([1, 1, 1, 0, 0],), 4), (([1],), 0)],
            "assign_cost": [(([[1, 2], [-5, 0]],), -3), (([],), 0)],
            "min_trips": [(([4, 4, 6, 6], 10), 2), (([], 5), 0), (([3, 3, 3], 5), 3)],
            "visit_all": [(([[0, 2, 1], [5, 0, 2], [8, 7, 0]],), 4), (([[9]],), 0)],
            "independent_sets": [((3, [(0, 1), (1, 2)]), 5), ((0, []), 1)],
            "order_count": [((3, [(0, 2), (1, 2)]), 2), ((1, [(0, 0)]), 0), ((0, []), 1)],
            "suffix_matches": [(("ababa",), [5, 0, 3, 0, 1]), (("",), [])],
            "block_length": [(("abab",), 2), (("ababa",), 5), (("界",), 1)],
            "palindrome_count": [(("aaa",), 6), (("",), 0)],
            "unique_subsequences": [(("aba",), 6), (("",), 0)],
            "exact_matches": [(("aaaa", "aa"), [0, 1, 2]), (("", "a"), [])],
            "queens": [((1,), 1), ((3,), 0), ((8,), 92)],
            "palindrome_parts": [(("aab",), [["a", "a", "b"], ["aa", "b"]]), (("",), [[]])],
            "sum_choices": [(([3, 1, 1, 2, 2], 4), [[1, 1, 2], [1, 3], [2, 2]]), (([1], 2), [])],
            "one_wall": [(([[0, 1, 0]],), 2), (([[0, 1, 1, 0]],), -1), (([[0]],), 0)],
            "jumps_to_zero": [
                (([1, 2, 1, 0], 0), 2),
                (([1, 1, 0], 1), 1),
                (([1, 1], 0), -1),
                (([0], 0), 0),
            ],
        }
        for name, examples in cases.items():
            for args, expected in examples:
                with self.subTest(name=name, args=args):
                    self.assertEqual(curriculum[name](*args), expected)
