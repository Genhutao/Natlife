"""静态检查教材与枚举样例，不执行生成的程序。"""

import ast
import json
import tokenize
import unittest
from collections import defaultdict
from io import StringIO

from natlife import language_lessons as lessons

# 每个主题选一个便于手算的输入，逐题核对输出约定。
_WORKED = {
    "search": (
        ["ababa", "aba"],
        {
            "starts": [0, 2],
            "count": 2,
            "first": 0,
            "last": 2,
            "ends": [2, 4],
            "disjoint": [0],
            "erase": "ba",
            "covered": [0, 1, 2, 3, 4],
            "mask": "*****",
            "overlap": True,
            "distances": [2],
            "free_run": 0,
        },
    ),
    "borders": (
        ["ababab"],
        {
            "lengths": [2, 4],
            "longest": "abab",
            "count": 2,
            "separate": 2,
            "periods": [2, 4, 6],
            "shortest_period": 2,
            "unit": "ab",
            "copies": 3,
            "tiles": [2, 6],
            "prefix_longest": [0, 0, 1, 2, 3, 4],
            "prefix_counts": [0, 0, 1, 1, 2, 2],
            "append": 0,
        },
    ),
    "alignment": (
        ["ab", "ba"],
        {
            "common_length": 1,
            "common_count": 2,
            "common_first": "a",
            "merge_length": 3,
            "merge_first": "aba",
            "delete": 2,
            "edit": 2,
            "weighted_edit": 3,
            "block": 1,
            "interval_pairs": 2,
            "suffix": 0,
            "embeddings": 0,
        },
    ),
    "palindrome": (
        ["abab"],
        {
            "occurrences": 6,
            "length": 3,
            "leftmost": "aba",
            "prefix": "aba",
            "extend": "ababa",
            "fewest": 2,
            "prefix_min": [1, 2, 1, 2],
            "partitions": 3,
            "optimal": 2,
            "three": False,
            "subsequence": 3,
            "deletions": 1,
        },
    ),
    "segment": (
        ["aaa", ["aa", "a"]],
        {
            "possible": True,
            "ways": 3,
            "prefix_lengths": [1, 2, 3],
            "prefix_counts": [1, 2, 3],
            "suffix_starts": [0, 1, 2],
            "min": 2,
            "max": 3,
            "min_count": 2,
            "max_count": 1,
            "longest": 3,
            "uncovered": 0,
            "lex": ["a", "a", "a"],
        },
    ),
    "schedule": (
        [[1, 0, 1]],
        {
            "max": 2,
            "min": 0,
            "all": 5,
            "best_count": 1,
            "few_days": 2,
            "many_days": 2,
            "nonempty": 2,
            "spaced": 1,
            "pair": 2,
            "ring": 1,
            "ring_count": 2,
            "lex": [0, 2],
        },
    ),
    "binary": (
        [4, 2],
        {
            "no11": 3,
            "no00": 3,
            "no111": 6,
            "short_runs": 6,
            "different": 4,
            "ring": 2,
            "two_runs": 3,
            "prefix": 2,
            "rise": 4,
            "even11": 3,
            "no010": 4,
            "has101": 2,
        },
    ),
    "bracket": (
        ["??????"],
        {
            "count": 5,
            "possible": True,
            "first": "((()))",
            "last": "()()()",
            "primitive": 2,
            "shallow": 1,
            "deep": 3,
            "bounded": 4,
            "two": 2,
            "one_peak": 1,
            "prefixes": [2, 4, 6],
            "heights": [0, 2, 4, 6],
        },
    ),
}


def _fingerprint(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class LanguageLessonsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(lessons.samples())
        cls.by_source = defaultdict(list)
        for q, source, family in cls.rows:
            cls.by_source[source].append((q, family))

    def test_unique_questions_and_programs(self):
        self.assertEqual(self.rows, list(lessons.samples()))
        prompts = set()
        structures = set()
        families = defaultdict(set)
        for source, rows in self.by_source.items():
            self.assertGreaterEqual(len(rows), 4)
            family = rows[0][1]
            self.assertTrue(family.startswith("language_"))
            self.assertEqual({f for _, f in rows}, {family})
            families[family].add(source)
            tree = ast.parse(source)
            structure = ast.dump(tree, include_attributes=False)
            self.assertNotIn(structure, structures)
            structures.add(structure)
            for q, _ in rows:
                self.assertEqual(q, q.strip())
                self.assertLessEqual(len(q), 192)
                self.assertRegex(q, r"[一-龥]")
                self.assertNotRegex(q, r"def solve|源代码|KMP|动态规划")
                self.assertNotIn(q, prompts)
                prompts.add(q)
        self.assertEqual(set(families), {"language_" + name for name in _WORKED})
        for programs in families.values():
            self.assertGreaterEqual(len(programs), 10)

    def test_signatures_and_source_size(self):
        for source, rows in self.by_source.items():
            with self.subTest(question=rows[0][0]):
                self.assertEqual(source, source.strip())
                self.assertLess(len(list(tokenize.generate_tokens(StringIO(source).readline))), 340)
                tree = ast.parse(source)
                self.assertEqual(len(tree.body), 1)
                fn = tree.body[0]
                self.assertIsInstance(fn, ast.FunctionDef)
                self.assertEqual(fn.name, "solve")
                self.assertFalse(fn.decorator_list)
                self.assertFalse(fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs)
                names = [arg.arg for arg in fn.args.args]
                self.assertTrue(names)
                for q, _ in rows:
                    positions = [q.index(name) for name in names]
                    self.assertEqual(positions, sorted(positions))
                for node in ast.walk(fn):
                    if isinstance(node, ast.Name):
                        self.assertNotIn(
                            node.id, {"exec", "eval", "compile", "open", "input", "__import__"}
                        )

    def test_examples_are_small_reproducible_json_data(self):
        for source, rows in self.by_source.items():
            with self.subTest(question=rows[0][0]):
                arity = len(ast.parse(source).body[0].args.args)
                cases = lessons.examples(source)
                self.assertIsInstance(cases, list)
                self.assertGreaterEqual(len(cases), 10)
                self.assertEqual(cases, lessons.examples(source, seed=412))
                self.assertNotEqual(cases, lessons.examples(source, seed=93))
                seen_inputs = set()
                for pair in cases:
                    self.assertIsInstance(pair, tuple)
                    args, answer = pair
                    self.assertIs(type(args), list)
                    self.assertEqual(len(args), arity)
                    self.assertEqual(json.loads(_fingerprint([args, answer])), [args, answer])
                    encoded = _fingerprint(args)
                    self.assertNotIn(encoded, seen_inputs)
                    seen_inputs.add(encoded)
                    for arg in args:
                        self.assertIn(type(arg), (int, bool, str, list))
                        if type(arg) is list:
                            self.assertTrue(all(type(x) in (str, int, bool) for x in arg))
                        if isinstance(arg, (list, str)):
                            self.assertLessEqual(len(arg), 12)
                    self.assertIn(type(answer), (int, bool, str, list))
                    if type(answer) is list and answer:
                        self.assertIn(type(answer[0]), (str, int))
                        self.assertTrue(all(type(x) is type(answer[0]) for x in answer))

    def test_distinct_semantics_on_common_examples(self):
        # 在每个主题的共同输入上，任意两题都应至少有一个可区分的输出。
        tables = defaultdict(list)
        for source, rows in self.by_source.items():
            cells = {_fingerprint(args): _fingerprint(out) for args, out in lessons.examples(source)}
            tables[rows[0][1]].append(cells)
        for family, rows in tables.items():
            with self.subTest(family=family):
                common = sorted(set.intersection(*(set(cells) for cells in rows)))
                self.assertGreaterEqual(len(common), 10)
                vectors = {tuple(cells[k] for k in common) for cells in rows}
                self.assertEqual(len(vectors), len(rows))
                self.assertTrue(all(len(set(vector)) > 1 for vector in vectors))

    def test_hand_checked_results_cover_all_tasks(self):
        seen = set()
        for source, (name, key, _) in lessons._lessons.items():
            args, table = _WORKED[name]
            with self.subTest(name=name, key=key):
                values = [value for given, value in lessons.examples(source) if given == args]
                self.assertEqual(_fingerprint(values), _fingerprint([table[key]]))
                self.assertNotIn((name, key), seen)
                seen.add((name, key))
        self.assertEqual(seen, {(name, k) for name, (_, table) in _WORKED.items() for k in table})

    def test_empty_inputs_and_ties(self):
        checks = [
            ("search", "erase", ["aabcbc", "abc"], "abc"),
            ("search", "first", ["", "a"], -1),
            ("borders", "append", [""], 2),
            ("borders", "append", ["abcab"], 1),
            ("alignment", "weighted_edit", ["", "ab"], 4),
            ("alignment", "weighted_edit", ["a", ""], 1),
            ("alignment", "common_count", ["ab", "xy"], 1),
            ("alignment", "embeddings", ["aaaa", "aa"], 6),
            ("alignment", "interval_pairs", ["aaaa", "aa"], 11),
            ("palindrome", "partitions", [""], 1),
            ("palindrome", "fewest", [""], 0),
            ("segment", "min", ["a", []], -1),
            ("segment", "possible", ["", []], True),
            ("segment", "uncovered", ["abxa", ["ab", "a"]], 1),
            ("schedule", "nonempty", [[-3, -1, -2]], -1),
            ("schedule", "ring_count", [[0]], 2),
            ("schedule", "lex", [[0, -1, 1, 0, 1, 0]], [0, 2, 4]),
            ("binary", "ring", [1, 1], 1),
            ("binary", "no11", [0, 0], 1),
            ("binary", "no11", [0, 1], 0),
            ("bracket", "first", [""], ""),
            ("bracket", "last", [")("], "-"),
            ("bracket", "heights", ["("], [1]),
            ("bracket", "heights", [")"], []),
        ]
        lookup = {(name, key): source for source, (name, key, _) in lessons._lessons.items()}
        for name, key, args, answer in checks:
            with self.subTest(name=name, key=key, args=args):
                cases = lessons.examples(lookup[name, key])
                actual = [out for given, out in cases if given == args]
                self.assertEqual(_fingerprint(actual), _fingerprint([answer]))

    def test_no_sharing_between_calls(self):
        for source in self.by_source:
            pristine = lessons.examples(source)
            for args, value in lessons.examples(source):
                for arg in args:
                    if type(arg) is list:
                        arg.append("changed")
                args.clear()
                if type(value) is list:
                    value.append("changed")
            self.assertEqual(lessons.examples(source), pristine)


if __name__ == "__main__":
    unittest.main()
