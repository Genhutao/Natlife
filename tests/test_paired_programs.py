"""Data and static checks only. No generated program is ever run in this process."""

import ast
import json
import unittest
from collections import Counter, defaultdict

from natlife.paired_programs import examples
from natlife.program_model import lex
from natlife.timeline import symbols


class PairedProgramsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(examples())

    def test_block_split(self):
        self.assertEqual(len(self.rows), 192)
        self.assertEqual(len({r.source for r in self.rows}), len(self.rows))
        self.assertEqual(sum(r.heldout for r in self.rows), 48)
        self.assertEqual(Counter(Counter(r.first for r in self.rows).values()), {12: 16})
        blocks = defaultdict(list)
        for r in self.rows:
            blocks[r.family, r.second].append(r)
        self.assertEqual(len(blocks), 8 * 12)
        for (family, second), block in blocks.items():
            self.assertEqual(len({r.first for r in block}), 2)
            self.assertEqual(len({r.heldout for r in block}), 1)
            self.assertEqual([a for a, _ in block[0].cases], [a for a, _ in block[1].cases])
        held = [r for r in self.rows if r.heldout]
        self.assertEqual(Counter(Counter(r.family for r in held).values()), {6: 8})
        self.assertEqual(Counter(Counter(r.second for r in held).values()), {4: 12})

    def test_text_and_source(self):
        prefix = "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。"
        seen = set()
        for r in self.rows:
            with self.subTest(first=r.first, second=r.second):
                tree = ast.parse(r.source)
                self.assertEqual(len(tree.body), 1)
                fn = tree.body[0]
                self.assertIsInstance(fn, ast.FunctionDef)
                self.assertEqual(fn.name, "solve")
                self.assertIsInstance(fn.body[-1], ast.Return)
                self.assertLessEqual(len(lex(r.source)), 378)
                args = [arg.arg for arg in fn.args.args]
                self.assertEqual(len(r.questions), 3)
                for q in r.questions:
                    self.assertNotIn(q, seen)
                    seen.add(q)
                    self.assertIn(f"solve({', '.join(args)})", q)
                    self.assertLessEqual(len(list(symbols(prefix + q))) + 2, 360)
                self.assertEqual(len(r.cases), 12)
                self.assertEqual(len({json.dumps(a) for a, _ in r.cases}), 12)
                for a, result in r.cases:
                    self.assertIsInstance(a, list)
                    self.assertEqual(len(a), len(args))
                    self.assertIn(type(result), (int, list))
                    if isinstance(result, list):
                        self.assertTrue(all(type(x) is int for x in result))

    def test_differentiating_cases(self):
        per_first = defaultdict(list)
        by_input = defaultdict(dict)
        for r in self.rows:
            per_first[r.first].append(r)
            by_input[r.family][r.first, r.second] = json.dumps([y for _, y in r.cases])
        for first, tasks in per_first.items():
            same_inputs = [a for a, _ in tasks[0].cases]
            distinct = {}
            for r in tasks:
                self.assertEqual([a for a, _ in r.cases], same_inputs)
                key = json.dumps([b for _, b in r.cases])
                self.assertNotIn(key, distinct, (first, r.second, distinct.get(key)))
                distinct[key] = r.second
            for a, b in zip(tasks[::2], tasks[1::2], strict=True):
                self.assertFalse(a.heldout and b.heldout)
        for family, fingerprints in by_input.items():
            inverse = defaultdict(list)
            for name, fingerprint in fingerprints.items():
                inverse[fingerprint].append(name)
            with self.subTest(family=family):
                self.assertEqual([names for names in inverse.values() if len(names) > 1], [])

    def test_hand_calculated_examples(self):
        rows = {(r.first, r.second): r.cases for r in self.rows}
        self.assertEqual(rows["window_max", "weight_right"][3][1], 50)
        self.assertEqual(rows["ending_weak", "rising"][2][1], 4)
        self.assertEqual(rows["previous_greater", "adjacent_max"][3][1], [0, 1, 1, 1, 1])
        self.assertEqual(rows["subtree_positive", "pairs_square"][1][1], 0)
        self.assertEqual(rows["border_suffix", "singletons_prefix"][3][1], [1, 2, 3, 4, 3])
        self.assertEqual(rows["distance_from", "odd_ranges"][4][1], 6)
        self.assertEqual(rows["rank_less", "pairs_abs"][4][1], 35)
        self.assertEqual(rows["component_size", "weight_left"][3][1], 12)


if __name__ == "__main__":
    unittest.main()
