import json
import unittest
from random import Random

from natlife.unseen_challenge import _REFERENCES, TASKS, _structured, examples


class TestUnseenChallenge(unittest.TestCase):
    def test_controls(self):
        controls = [
            (([1, 2, 3],), 4),
            (([1, 2, 2, 3, 3],), 4),
            (("cabcab",), 1),
            (([[0, 4, 7], [2, 4, 3], [1, 2, 5]],), 8),
            ((3, [[0, 2], [1, 2]]), [3, 3, 2]),
            (([[0, 1], [1, 0]], 0), -1),
            (([1, 1, 4], 2), 3),
            (("abb",), "abba"),
            (([3, 1, 5, 8],), 167),
            ((3, [[0, 1], [1, 0], [2, 2]]), [2, 3, 3]),
        ]
        for ref, (args, expected) in zip(_REFERENCES, controls, strict=True):
            self.assertEqual(ref(*args), expected)

    def test_structured(self):
        for i, ref in enumerate(_REFERENCES):
            for seed in range(4):
                for args, expected in _structured(i, Random(seed), small=True):
                    self.assertEqual(ref(*args), expected, i)

    def test_protocol(self):
        self.assertEqual(len(set(TASKS)), 10)
        for i in range(10):
            cases = list(examples(i))
            self.assertEqual(cases, list(examples(i, seed=1729)))
            self.assertNotEqual(cases, list(examples(i, seed=1730, count=64)))
            self.assertTrue(64 < len(cases) <= 1024)
            for args, expected in cases:
                self.assertEqual(json.loads(json.dumps(args)), list(args))
                self.assertIn(type(expected), (int, str, list))
                if isinstance(expected, (str, list)):
                    self.assertLessEqual(len(expected), 8192)
                if isinstance(expected, list):
                    self.assertTrue(all(type(v) is int for v in expected))
                if type(expected) is int:
                    self.assertLess(abs(expected), 2**53)

    def test_invalid(self):
        for i, count in [(-1, 1), (10, 1), (3, -1), (6, 1024)]:
            with self.assertRaises(ValueError):
                list(examples(i, count=count))
