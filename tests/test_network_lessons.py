"""Check lesson text and reference examples without running generated code."""

import ast
import json
import random
import tokenize
import unittest
from collections import defaultdict
from io import StringIO

from natlife import network_lessons as network


class NetworkLessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lessons = {(t.family, t.mode): t.source for t in network._LESSONS}
        cls.samples = list(network.samples())

    def test_unique_questions_and_programs(self):
        self.assertEqual(self.samples, list(network.samples()))
        questions = {}
        sources = defaultdict(set)
        families = defaultdict(set)
        for question, source, family in self.samples:
            self.assertTrue(family.startswith("network_"))
            self.assertEqual(questions.setdefault(question, source), source)
            self.assertLessEqual(len(question), 192)
            self.assertEqual(question, question.strip())
            self.assertIn("solve", question)
            sources[source].add(question)
            families[family].add(source)
        self.assertEqual(len(questions), len(self.samples))
        self.assertEqual(set(sources), set(self.lessons.values()))
        self.assertEqual(len(sources), len(self.lessons))
        self.assertTrue(6 <= len(families) <= 9)
        for group in families.values():
            self.assertGreaterEqual(len(group), 10)
        for source, prompts in sources.items():
            self.assertGreaterEqual(len(prompts), 4)
            signature = ", ".join(arg.arg for arg in ast.parse(source).body[0].args.args)
            for question in prompts:
                self.assertIn(signature, question)

    def test_static_solution_contract(self):
        for label, source in self.lessons.items():
            with self.subTest(lesson=label):
                self.assertEqual(source.rstrip(), source)
                tree = ast.parse(source)
                self.assertEqual(len(tree.body), 1)
                solve = tree.body[0]
                self.assertIsInstance(solve, ast.FunctionDef)
                self.assertEqual(solve.name, "solve")
                self.assertFalse(solve.decorator_list or solve.args.kwonlyargs or solve.args.defaults)
                self.assertIsNone(solve.args.vararg)
                self.assertIsNone(solve.args.kwarg)
                self.assertIsInstance(solve.body[-1], ast.Return)
                tokens = list(tokenize.generate_tokens(StringIO(source).readline))
                self.assertLess(len(tokens), 340)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        self.assertEqual([alias.name for alias in node.names], ["heapq"])
                    elif isinstance(node, ast.ImportFrom):
                        self.assertEqual(node.module, "collections")
                        self.assertEqual([alias.name for alias in node.names], ["deque"])
                    elif isinstance(node, ast.Name):
                        self.assertNotIn(node.id, {"eval", "exec", "compile", "open", "__import__"})

    def check_json_input(self, value):
        if type(value) is list:
            for child in value:
                self.check_json_input(child)
        else:
            self.assertIn(type(value), (str, int, bool))

    def test_reference_contract_and_reproducibility(self):
        before = random.getstate()
        for label, source in self.lessons.items():
            with self.subTest(lesson=label):
                arity = len(ast.parse(source).body[0].args.args)
                cases = network.examples(source)
                self.assertEqual(cases, network.examples(source, seed=412))
                self.assertIsNot(cases[0][0], network.examples(source)[0][0])
                self.assertNotEqual(cases, network.examples(source, seed=81))
                for seed in (412, 81):
                    answers = {}
                    for args, expected in network.examples(source, seed):
                        self.assertIs(type(args), list)
                        self.assertEqual(len(args), arity)
                        self.check_json_input(args)
                        if type(expected) is list:
                            self.assertTrue(
                                all(type(v) is int for v in expected)
                                or all(type(v) is str for v in expected)
                            )
                        else:
                            self.assertIn(type(expected), (int, str, bool))
                        key = json.dumps(args)
                        value = json.dumps(expected)
                        self.assertEqual(answers.setdefault(key, value), value)
                    self.assertGreaterEqual(len(answers), 10)
                    self.assertGreaterEqual(len(set(answers.values())), 2)
        self.assertEqual(before, random.getstate())

    def test_distinct_tasks_per_family(self):
        signatures = defaultdict(set)
        for (family, mode), source in self.lessons.items():
            outcomes = json.dumps([value for _, value in network.examples(source)])
            self.assertNotIn(outcomes, signatures[family], (family, mode))
            signatures[family].add(outcomes)

    def check_case(self, name, index, values):
        for mode, expected in values.items():
            with self.subTest(family=name, mode=mode, case=index):
                source = self.lessons[("network_" + name, mode)]
                _, result = network.examples(source)[index]
                self.assertEqual(type(result), type(expected))
                self.assertEqual(result, expected)

    def test_group_and_tree_references(self):
        self.check_case(
            "groups",
            4,
            {
                "count": 2,
                "largest": 3,
                "smallest": 2,
                "isolated": 0,
                "pairs": 4,
                "apart": 6,
                "profile": [2, 3],
                "join": 1,
                "redundant": 0,
                "local": [2, 3, 3, 3, 2],
                "labels": [0, 1, 1, 1, 0],
                "same": True,
                "threshold": 0,
            },
        )
        self.check_case("groups", 1, {"redundant": 1, "same": True, "isolated": 1})
        self.check_case("trees", 0, {"parent": [-1], "leaves": [1], "diameter": 0, "edge_use": []})
        self.check_case(
            "trees",
            4,
            {
                "parent": [-1, 2, 0, 1, 3, 4],
                "depth": [0, 2, 1, 3, 4, 5],
                "children": [1, 1, 1, 1, 1, 0],
                "farthest": [5],
                "layers": [1] * 6,
                "height": [5, 3, 4, 2, 1, 0],
                "leaves": [1] * 6,
                "diameter": 5,
                "size": [6, 4, 5, 3, 2, 1],
                "edge_use": [9, 8, 5, 8, 5],
                "total": [15, 9, 11, 9, 11, 15],
                "medians": [1, 3],
                "pair_sum": 35,
            },
        )

    def test_road_and_terrain_references(self):
        self.check_case(
            "roads",
            4,
            {
                "all": [0, 3, 7, 10],
                "incoming": [0, 5, 1, -1],
                "peak": [0, 3, 4, 4],
                "square": [0, 9, 25, 34],
                "limit": [0, 3, 7, 10],
                "target": 7,
                "budget": 2,
                "sum": 20,
                "farthest": [3],
                "cover": 10,
                "round": [0, 8, 8, -1],
                "free": 0,
            },
        )
        self.check_case("roads", 6, {"tax": [6, 10, 5, 0]})
        self.check_case("roads", 1, {"target": -1, "free": -1, "cover": -1})
        self.check_case(
            "terrain",
            8,
            {
                "land": 1,
                "largest": 17,
                "profile": [17],
                "diagonal": 1,
                "diagonal_max": 17,
                "lakes": 2,
                "water": 3,
                "shore": 28,
                "coast": 28,
                "inner": [],
                "border": 17,
                "across": 1,
                "single": 0,
            },
        )
        self.check_case("terrain", 4, {"diagonal": 1, "land": 2, "single": 2, "coast": 4})
        self.check_case("terrain", 7, {"inner": [2], "border": 0, "across": 0})

    def test_board_and_job_references(self):
        self.check_case(
            "boards",
            8,
            {
                "walk": 4,
                "eight": 2,
                "diagonal": 2,
                "knight": 4,
                "forward": 4,
                "slant": 2,
                "horizontal": 3,
                "vertical": 3,
                "wrap": 2,
                "reach": 9,
                "break1": 4,
                "break2": 4,
                "ways": 6,
            },
        )
        self.check_case("boards", 4, {"walk": -1, "break1": -1, "break2": 3, "ways": 0})
        self.check_case(
            "jobs",
            4,
            {
                "possible": True,
                "least": [0, 1, 2, 3],
                "greatest": [0, 2, 1, 3],
                "unique": False,
                "blocked": [],
                "done": 4,
                "rounds": [1, 2, 2, 3],
                "duration": 3,
                "peak": 2,
                "final": [3],
                "waiting": 4,
                "deadline": [1, 2, 2, 3],
                "chains": 2,
            },
        )
        self.check_case(
            "jobs",
            5,
            {
                "possible": False,
                "unique": False,
                "blocked": [1, 2, 4],
                "rounds": [1, -1, -1, 2, -1],
                "deadline": [],
                "chains": 0,
                "least": [],
                "done": 2,
            },
        )

    def test_link_and_matrix_references(self):
        self.check_case(
            "links",
            5,
            {
                "min": 7,
                "max": 9,
                "bottleneck": 3,
                "floor": 3,
                "forest": 7,
                "expensive": 9,
                "savings": 6,
                "split": 4,
                "split_max": 6,
                "profile": [2, 2, 3],
                "cap": 1,
                "budget": 3,
                "indices": [1, 2, 4],
            },
        )
        self.check_case("links", 1, {"min": 0, "savings": 7, "floor": 0, "indices": []})
        self.check_case("links", 4, {"min": -1, "forest": 4, "expensive": 4, "indices": []})
        self.check_case(
            "matrix",
            5,
            {
                "min": 6,
                "max": 6,
                "diag_min": 4,
                "diag_max": 6,
                "absolute": 6,
                "floor": 1,
                "ceiling": 3,
                "ways_min": 2,
                "ways_max": 2,
                "cap": 2,
                "strict": 2,
                "energy": 1,
                "slope": 1,
            },
        )
        self.check_case("matrix", 0, {"energy": 5, "slope": 0, "strict": 1})
        self.check_case("matrix", 8, {"energy": 13, "min": -15, "max": -12})


if __name__ == "__main__":
    unittest.main()
