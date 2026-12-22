"""Check the held-out labels using hand-calculated examples and the scalar reference."""

import re
import unittest

from natlife.order_unseen import QUESTIONS
from natlife.order_unseen_gold import GOLD
from natlife.order_verify import reference


class TestOrderUnseen(unittest.TestCase):
    def test_inventory_and_signatures(self):
        self.assertIsInstance(QUESTIONS, tuple)
        self.assertIsInstance(GOLD, tuple)
        self.assertEqual(len(QUESTIONS), 24)
        self.assertEqual(len(GOLD), 24)
        self.assertEqual(len(set(QUESTIONS)), 24)
        self.assertEqual(len({label.tokens() for label in GOLD}), 24)
        for number, (prompt, label) in enumerate(zip(QUESTIONS, GOLD), 1):
            with self.subTest(number=number):
                signatures = re.findall(r"solve\(([^()]*)\)", prompt)
                self.assertEqual(len(signatures), 1)
                self.assertEqual(len(signatures[0].split(",")), label.arity)

    def test_counterfactuals(self):
        # Each adjacent pair uses exactly the same arguments.
        examples = (
            (([3, -1, 3], 3), (1, 3)),
            (([1, 2, 4, 5], 0, 2), (4, 6)),
            (([1, 2, 2, 3],), (2, 1)),
            (([[3, 5, 6], [1, 3, 4], [2, 6, 7]],), (7, 10)),
            (([-2, 1],), (998244348, 1)),
            (([0, 1, 1, 4], 3), (1, 3)),
        )
        for i, (args, expected) in enumerate(examples):
            with self.subTest(pair=i + 1):
                left, right = GOLD[2 * i : 2 * i + 2]
                self.assertEqual(sum(a != b for a, b in zip(left.tokens(), right.tokens())), 1)
                self.assertNotEqual(*expected)
                self.assertEqual((reference(left, *args), reference(right, *args)), expected)

    def test_examples_and_boundaries(self):
        # Each row has the same one-based position as its question.
        cases = (
            ((([0], 0), 1), (([], -1), -1)),
            ((([3], 3), -1), (([-2], -3), 1)),
            ((([1, 2, 4, 5], 0, 0), 0), (([2, 8, 4], 0, 1), 2)),
            ((([1, 2, 4, 5], 0, 0), 2), (([2], 0, 1), 0)),
            ((([3, 3, 3],), 3), (([],), 1)),
            ((([2, 1, 1, 2],), 1), (([],), 1)),
            ((([[2, 4, -1]],), 0), (([[5, 7, 2], [1, 4, 3]],), 5)),
            ((([[1, 3, -4], [1, 3, 9]],), 9), (([],), 0)),
            ((([1, 2, 1],), 11), (([],), 0)),
            ((([1, 2, 1],), 18), (([],), 0)),
            ((([0, 1, 1, 4], 1), 0), (([0, 1, 1, 4], 6), 4)),
            ((([0, 1, 1, 4], 1), 4), (([0, 1, 1, 4], 6), 0)),
            ((([0, 0, -2],), 4), (([3, 1, 2, 0],), 2), (([],), 1)),
            ((([[0, 4, 40], [2, 4, -7], [0, 2, 5], [0, 2, 5]],), 3), (([],), 1)),
            ((([[4, 6, 8], [1, 4, 9], [7, 8, 50], [3, 5, 9]],), 2), (([],), 0)),
            ((([2, 1, 4, 4],), 8), (([4, 0, 3],), 4), (([],), 0)),
            ((([2, -1, 3],), 11), (([1000000008, 0],), 1), (([],), 0)),
            ((([2, -1, 2], 3), 2), (([2, -1, 2], 6), -1)),
            ((([0, 1, -1], -1, 1), 3), (([0], 0, 0), 0)),
            ((([3, -3, 0, 2], 0), 3), (([1, -1], 4), -1), (([], 0), -1)),
            ((([-5, -3, -1], 0), 2), (([4, 1], 1), 0)),
            ((([5, 1, 4, 5],), 2), (([1, 1, 2],), 0)),
            ((([1, 3, 1, 5], 2, 6), 4), (([2, 2, 2], 3, 4), 3)),
            ((([4, 4, 3, 1, 3, -2],), 8), (([-1, -2],), 0), (([],), 0)),
        )
        self.assertEqual(len(cases), len(GOLD))
        for number, (label, examples) in enumerate(zip(GOLD, cases), 1):
            for example, (args, expected) in enumerate(examples, 1):
                with self.subTest(number=number, example=example):
                    self.assertEqual(len(args), label.arity)
                    self.assertEqual(reference(label, *args), expected)


if __name__ == "__main__":
    unittest.main()
