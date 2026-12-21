"""Corpus contracts and reference answers. Generated solve functions are never run."""

import ast
import io
import json
import tokenize
import unittest
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Keep the corpus test independent of the application and model startup.
_path = Path(__file__).resolve().parents[1] / "natlife" / "range_lessons.py"
_spec = spec_from_file_location("range_lessons", _path)
lessons = module_from_spec(_spec)
_spec.loader.exec_module(lessons)


class RangeLessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = tuple(lessons.samples())
        cls.by_source = defaultdict(list)
        cls.families = defaultdict(set)
        for question, source, family in cls.rows:
            cls.by_source[source].append(question)
            cls.families[family].add(source)

    def test_unique_questions_and_coverage(self):
        self.assertEqual(self.rows, tuple(lessons.samples()))
        self.assertEqual(len({q for q, _, _ in self.rows}), len(self.rows))
        self.assertIn(len(self.families), range(6, 10))
        self.assertEqual(sum(map(len, self.families.values())), len(self.by_source))
        for name, sources in self.families.items():
            self.assertTrue(name.startswith("range_"))
            self.assertGreaterEqual(len(sources), 10)
        for questions in self.by_source.values():
            self.assertGreaterEqual(len(questions), 4)
            for question in questions:
                self.assertEqual(question, question.strip())
                self.assertGreater(len(question), 0)
                self.assertLessEqual(len(question), 192)
                self.assertNotIn("def solve", question)

    def test_static_programs_and_argument_order(self):
        distinct_trees = set()
        for source, questions in self.by_source.items():
            with self.subTest(question=questions[0]):
                self.assertEqual(source, source.strip())
                tree = ast.parse(source)
                self.assertEqual(len(tree.body), 1)
                func = tree.body[0]
                self.assertIsInstance(func, ast.FunctionDef)
                self.assertEqual(func.name, "solve")
                self.assertFalse(func.decorator_list)
                self.assertFalse(func.args.defaults or func.args.kwonlyargs)
                self.assertIsNone(func.args.vararg)
                self.assertIsNone(func.args.kwarg)
                self.assertTrue(func.args.args)
                for q in questions:
                    positions = [q.index(arg.arg) for arg in func.args.args]
                    self.assertEqual(positions, sorted(positions))
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, ast.Import)
                    if isinstance(node, ast.ImportFrom):
                        self.assertIn(node.module, ("collections", "bisect"))
                    if isinstance(node, ast.Name):
                        self.assertNotIn(node.id, ("eval", "exec", "compile", "open", "__import__"))
                tokens = tokenize.generate_tokens(io.StringIO(source).readline)
                self.assertLess(sum(1 for _ in tokens), 340)
                distinct_trees.add(ast.dump(tree))
        self.assertEqual(len(distinct_trees), len(self.by_source))

    def _check_arg(self, value):
        if isinstance(value, list):
            for item in value:
                self._check_arg(item)
        else:
            self.assertIn(type(value), (bool, int, str))

    def test_examples_are_small_repeatable_and_fresh(self):
        for source, questions in self.by_source.items():
            with self.subTest(question=questions[0]):
                arity = len(ast.parse(source).body[0].args.args)
                cases = lessons.examples(source)
                self.assertIsInstance(cases, list)
                self.assertGreaterEqual(len({json.dumps(a) for a, _ in cases}), 10)
                self.assertEqual(cases, lessons.examples(source, seed=412))
                self.assertNotEqual(cases, lessons.examples(source, seed=413))
                self.assertTrue(any(not args[0] for args, _ in cases))
                for args, value in cases:
                    self.assertIsInstance(args, list)
                    self.assertEqual(len(args), arity)
                    self._check_arg(args)
                    if isinstance(value, list):
                        self.assertIn({type(v) for v in value}, (set(), {int}, {str}))
                    else:
                        self.assertIn(type(value), (int, bool, str))
                    self.assertLess(len(json.dumps([args, value])), 400)
                cases[0][0][0].append(99)
                self.assertEqual(lessons.examples(source)[0][0][0], [])
        with self.assertRaises(ValueError):
            lessons.examples("unknown")

    def test_each_variant_has_a_distinguishing_example(self):
        for family, sources in self.families.items():
            with self.subTest(family=family):
                profiles = [
                    {json.dumps(args): json.dumps(value) for args, value in lessons.examples(src)}
                    for src in sources
                ]
                common = sorted(set.intersection(*(set(profile) for profile in profiles)))
                self.assertTrue(common)
                results = {tuple(profile[key] for key in common) for profile in profiles}
                self.assertEqual(len(results), len(sources))

    def _check_result(self, family, words, args, expected):
        sources = {
            source
            for q, source, name in self.rows
            if name == "range_" + family and all(word in q for word in words)
        }
        self.assertEqual(len(sources), 1, (family, words))
        answers = [value for a, value in lessons.examples(sources.pop()) if a == args]
        self.assertTrue(answers, (family, words, args))
        self.assertTrue(all(value == expected for value in answers), (family, words, answers))

    def test_reference_boundaries_by_hand(self):
        data = [[4, 4, 1, 4, 0], 4]
        self._check_result("window", ["最大值第一次"], data, [0, 1])
        self._check_result("window", ["最大值最后一次"], data, [3, 3])
        self._check_result(
            "neighbors", ["向右找", "严格大于", "距离"], [[-2, 1, -2, 1, -2]], [1, 0, 1, 0, 0]
        )
        self._check_result("frequency", ["合计需要删除", "起止下标"], [[4, 4, 1, 4, 0], 1], [1, 4])
        self._check_result("prefix", ["元素之和", "最小长度"], [[1, -1, 0, 1, -1], 0], 1)
        changes = [[1, -1], [[0, 1, 1], [1, 0, 1], [0, 0, 0], [1, 0, 1]]]
        self._check_result("fenwick", ["加上", "正数的个数"], changes, [1, 1])
        self._check_result("fenwick", ["改为", "正数的个数"], changes, [2, 1])
        self._check_result("merge", ["严格大于后项的两倍", "作为前项"], [[-4, -2, -3, -1]], [1, 1, 0, 0])
        self._check_result(
            "offline",
            ["l≤x<r", "跨度"],
            [[[1, 3, 2], [3, 5, 4]], [5, 0, 1, 3, 4, 3]],
            [0, 0, 2, 2, 2, 2],
        )
        self._check_result(
            "subsequence",
            ["后一项严格大于前一项", "最后保留项"],
            [[3, 1, 3, 2, 0, 2]],
            [1, 1, 2, 2, 1, 2],
        )
        self._check_result(
            "lookup",
            ["离区间中点"],
            [[-5, -2, 2, 5], [[-3, 3], [-5, 5], [-5, 2], [0, 4]]],
            [-2, -2, -2, 2],
        )


if __name__ == "__main__":
    unittest.main()
