from unittest import TestCase

from natlife.program_actions_run import hashed
from natlife.program_shadow import inspect, partitions, split


class Folds(TestCase):
    def test_joined_aliases_and_shared_phrases(self):
        train = [
            ("输入", "def solve(x):\n    return x", "a"),
            ("输出", "def solve(z):\n    return z", "synonym"),
            ("输出", "def solve(z):\n    return z+1", "same_question"),
            ("另一个", "def solve(z):\n    return z-1", "same_question"),
            ("长度", "def solve(b):\n    return len(b)", "b"),
            ("加总", "def solve(b):\n    return sum(b)", "c"),
        ]
        groups, codes = partitions(train)
        self.assertEqual(groups, partitions(train)[0])
        self.assertEqual(sorted(map(len, groups)), [1, 1, 4])
        count = 0
        for i in range(3):
            fit, qs = split(groups, codes, i)
            count += len(qs)
            self.assertTrue(set(qs).isdisjoint(codes[src] for _, src, _ in fit))
        self.assertEqual(count, 5)
        with self.assertRaises(ValueError):
            partitions(train, 4)

    def test_no_execution(self):
        target = "def solve(a0):\n    return a0"
        entry = dict(target=hashed(target), question=hashed("q"), answer=None)
        self.assertEqual(inspect([entry], {target: "q"}), {"empty": 1})
        entry["answer"] = "def solve(a):\n    return a + 1"
        self.assertEqual(inspect([entry], {target: "q"}), {"different": 1})
        with self.assertRaises(ValueError):
            inspect([entry], {target: "new"})
