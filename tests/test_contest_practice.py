"""Check the exercise data contract without executing any solution on the host."""

import ast
import re
import unittest
from collections import defaultdict

from natlife.contest_practice import examples, samples
from natlife.program_model import lex


class ContestPracticeTests(unittest.TestCase):
    def test_distinct_problems_and_phrasings(self):
        prompts = set()
        families = defaultdict(set)
        programs = {}
        for prompt, source, family in samples():
            with self.subTest(family=family, prompt=prompt):
                self.assertNotIn(prompt, prompts)
                self.assertTrue(prompt.strip())
                self.assertLessEqual(len(prompt), 190)
                self.assertRegex(prompt, r"[\u4e00-\u9fff]")
                self.assertEqual(programs.setdefault(family, source), source)
            prompts.add(prompt)
            families[family].add(prompt)
        self.assertEqual(len(families), 31)
        self.assertEqual(len(families), len(set(programs.values())))
        for family, prompts in families.items():
            self.assertGreaterEqual(len(prompts), 3, family)

    def test_program_shape_and_argument_order(self):
        for prompt, source, family in samples():
            with self.subTest(family=family, prompt=prompt):
                self.assertLessEqual(len(lex(source)), 360)
                tree = ast.parse(source)
                self.assertEqual(len(tree.body), 1)
                function = tree.body[0]
                self.assertIsInstance(function, ast.FunctionDef)
                self.assertEqual(function.name, "solve")
                self.assertFalse(function.decorator_list)
                self.assertFalse(function.args.defaults)
                self.assertFalse(function.args.kwonlyargs)
                self.assertFalse(function.args.posonlyargs)
                self.assertIsNone(function.args.vararg)
                self.assertIsNone(function.args.kwarg)
                positions = []
                for arg in function.args.args:
                    name = re.escape(arg.arg)
                    match = re.search(rf"(?<![a-zA-Z_]){name}(?![a-zA-Z_])", prompt)
                    self.assertIsNotNone(match, arg.arg)
                    positions.append(match.start())
                self.assertEqual(positions, sorted(positions))

    def assert_case_value(self, value):
        if isinstance(value, list):
            for item in value:
                self.assert_case_value(item)
        else:
            self.assertIn(type(value), (int, bool, str))

    def test_examples_match_signature(self):
        programs = {source: family for _, source, family in samples()}
        for source, family in programs.items():
            with self.subTest(family=family):
                arity = len(ast.parse(source).body[0].args.args)
                cases = examples(source)
                self.assertIsInstance(cases, list)
                self.assertGreaterEqual(len(cases), 5)
                self.assertEqual(len(cases), len({repr(args) for args, _ in cases}))
                for args, expected in cases:
                    self.assertIsInstance(args, list)
                    self.assertEqual(len(args), arity)
                    self.assert_case_value(args)
                    self.assert_case_value(expected)

    def test_example_lists_are_independent(self):
        source = next(s for _, s, family in samples() if family == "contest_threshold_paths")
        original = examples(source)
        working = examples(source, seed=412)
        self.assertEqual(working, original)
        args, expected = next(pair for pair in working if pair[0][1])
        args[1][0][0] = -999
        expected.clear()
        self.assertEqual(examples(source), original)
        self.assertNotEqual(working, original)


if __name__ == "__main__":
    unittest.main()
