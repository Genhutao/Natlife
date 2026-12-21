"""Check the exercise manifest without executing candidate programs on the host."""

import ast
import json
import unittest
from collections import defaultdict

from natlife.program_model import lex
from natlife.technique_practice import examples, samples
from natlife.timeline import symbols


class TechniquePracticeTest(unittest.TestCase):
    def test_program_and_question_metadata(self):
        by_source = defaultdict(list)
        seen = set()
        families = set()
        for question, source, family in samples():
            self.assertNotIn(question, seen)
            seen.add(question)
            self.assertLessEqual(len(list(symbols(question))), 190)
            self.assertEqual(question.strip(), question)
            self.assertTrue(family.startswith("technique_"))
            families.add(family)
            by_source[source].append((question, family))
        self.assertEqual(len(by_source), 32)
        self.assertEqual(len(families), 32)
        for source, prompts in by_source.items():
            with self.subTest(family=prompts[0][1]):
                self.assertGreaterEqual(len(prompts), 3)
                self.assertEqual(len({label for _, label in prompts}), 1)
                self.assertEqual(source, source.strip())
                self.assertLessEqual(len(lex(source)), 245)
                tree = ast.parse(source)
                self.assertEqual(len(tree.body), 1)
                function = tree.body[0]
                self.assertIsInstance(function, ast.FunctionDef)
                self.assertEqual(function.name, "solve")
                self.assertTrue(function.args.args)
                for question, _ in prompts:
                    for arg in function.args.args:
                        self.assertIn(arg.arg, question)

    def test_json_cases_and_fresh_copies(self):
        count = 0
        for source in dict.fromkeys(src for _, src, _ in samples()):
            cases = examples(source)
            arity = len(ast.parse(source).body[0].args.args)
            inputs = set()
            outputs = set()
            for args, answer in cases:
                self.assertIsInstance(args, list)
                self.assertEqual(len(args), arity)
                key = json.dumps(args, allow_nan=False)
                self.assertNotIn(key, inputs)
                inputs.add(key)
                outputs.add(json.dumps(answer, allow_nan=False))
            self.assertGreaterEqual(len(inputs), 7)
            self.assertGreaterEqual(len(outputs), 2)
            count += len(cases)
            cases[0][0].clear()
            self.assertEqual(examples(source), examples(" " + source + "\n", seed=3))
            self.assertEqual(len(examples(source)[0][0]), arity)
        self.assertEqual(count, 244)
        with self.assertRaises(KeyError):
            examples("missing")
