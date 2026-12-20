"""Checks for deterministic lesson sources. Never run a candidate prediction."""

import ast
import io
import math
import tokenize
import unittest
from collections import Counter, defaultdict
from copy import deepcopy

from natlife import structured_lessons as lessons


def _reference(program):
    # Restrict execution to this module's locally generated lesson catalog.
    if program not in lessons._catalog():
        raise ValueError("not a lesson")
    namespace = {}
    exec(compile(program, "<structured lesson>", "exec"), namespace)
    return namespace["solve"]


class StructuredLessonsTest(unittest.TestCase):
    def test_split_questions_and_program_format(self):
        train = list(lessons.samples())
        held = list(lessons.samples(heldout=True))
        self.assertEqual(held, list(lessons.samples(held_out=True)))
        self.assertEqual(len({q for q, _, _ in train + held}), 640)
        self.assertEqual(len(lessons._catalog()), 160)
        self.assertFalse({p for _, p, _ in train} & {p for _, p, _ in held})
        for rows, expected in ((train, 32), (held, 8)):
            groups = defaultdict(list)
            for question, program, family in rows:
                self.assertLessEqual(len(question), 170)
                self.assertRegex(question, "[一-龥]")
                self.assertEqual(lessons._catalog()[program][0], family)
                groups[family, program].append(question)
            self.assertEqual(Counter(f for f, _ in groups), {f: expected for f in lessons._FAMILIES})
            for (_, program), questions in groups.items():
                self.assertEqual(len(questions), 4)
                self.assertEqual(len(set(questions)), 4)
                body = ast.parse(program).body
                self.assertEqual(len(body), 1)
                self.assertIsInstance(body[0], ast.FunctionDef)
                self.assertEqual(body[0].name, "solve")
                tokens = list(tokenize.generate_tokens(io.StringIO(program).readline))
                self.assertLessEqual(len(tokens), 350)

    def test_combination_holdouts_keep_every_individual_choice(self):
        for family in lessons._FAMILIES:
            specs = [(spec, held) for name, spec, held in lessons._specs() if name == family]
            train = {spec for spec, held in specs if not held}
            holdout = {spec for spec, held in specs if held}
            # Index 1 is overlap, objective, or threshold key. Both values of
            # this axis should be absent for each withheld combination.
            settings = {spec[:1] + spec[2:] for spec in train}
            hidden = {spec[:1] + spec[2:] for spec in holdout}
            self.assertTrue(settings.isdisjoint(hidden))
            self.assertEqual(len(hidden), 4)
            for axis in range(len(specs[0][0])):
                self.assertTrue({s[axis] for s in holdout} <= {s[axis] for s in train})

    def test_all_references_and_distinct_behaviors(self):
        common_inputs = {}
        signatures = defaultdict(set)
        for program, (family, spec) in lessons._catalog().items():
            with self.subTest(family=family, spec=spec):
                solve = _reference(program)
                cases = lessons.examples(program)
                self.assertEqual(len(cases), 32)
                fixed = cases[:16]
                inputs = [args for args, _ in fixed]
                self.assertEqual(common_inputs.setdefault(family, inputs), inputs)
                # A witness for every pair of programs must exist among the
                # fixed cases, independent of the random generator or seed.
                signature = repr([answer for _, answer in fixed])
                self.assertNotIn(signature, signatures[family])
                signatures[family].add(signature)
                for args, expected in cases:
                    actual = solve(*deepcopy(args))
                    self.assertEqual(actual, expected, args)
                    self.assertIs(type(actual), type(expected))

    def test_examples_are_reproducible_and_isolated(self):
        for family in lessons._FAMILIES:
            program = next(p for p, (name, _) in lessons._catalog().items() if name == family)
            cases = lessons.examples(program, seed=7)
            self.assertEqual(cases, lessons.examples(program, seed=7))
            self.assertNotEqual(cases, lessons.examples(program, seed=8))
            cases[0][0].clear()
            self.assertTrue(lessons.examples(program, seed=7)[0][0])
        with self.assertRaises(ValueError):
            lessons.examples("def solve(a):\n    return 42\n")

    def test_matching_borders_and_greedy_restarts(self):
        overlap = _reference(lessons._match_code("case", True, "starts"))
        disjoint = _reference(lessons._match_code("case", False, "starts"))
        self.assertEqual(overlap("AaAaAaA", "aAA"), [0, 1, 2, 3, 4])
        self.assertEqual(disjoint("AaAaAaA", "aAA"), [0, 3])
        self.assertEqual(overlap("a" * 10000 + "B", "A" * 200 + "b"), [9800])

    def test_assignment_counts_distinguish_equal_jobs(self):
        solve = _reference(lessons._assign_code("gap", "min", True, True))
        self.assertEqual(solve([1], [1]), [-1, 0])
        self.assertEqual(solve([5], [5, 5, 5]), [0, 2])
        n = 14
        derangements = sum((-1) ** i * (math.factorial(n) // math.factorial(i)) for i in range(n + 1))
        self.assertEqual(solve([5] * n, [5] * n), [0, derangements])

    def test_merge_counts_trees_without_interleavings(self):
        line = _reference(lessons._merge_code("total", "min", False, True))
        circle = _reference(lessons._merge_code("total", "min", True, True))
        self.assertEqual(line([2, 10, 2]), [26, 2])
        self.assertEqual(circle([2, 10, 2]), [18, 2])
        self.assertEqual(circle([9]), [0, 1])
        # Each start admits exactly Catalan(8) bracketings with zero cost.
        self.assertEqual(circle([0] * 9), [0, 9 * 1430])

    def test_offline_queries_ties_and_order(self):
        inclusive = _reference(lessons._offline_code("raw", True, "<="))
        strict = _reference(lessons._offline_code("index", False, ">"))
        a = [-3, 4, -2, 2, 0, 5]
        q = [[0, 5, 3], [0, 5, 2], [1, 4, 2], [0, 5, 2], [0, 5, -1], [2, 2, 2]]
        self.assertEqual(inclusive(a, q), [-3, 0, 0, 0, 0, -2])
        self.assertEqual(strict(a, q), [6, 6, 1, 6, 13, 0])


if __name__ == "__main__":
    unittest.main()
