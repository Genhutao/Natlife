"""只检查独立评测数据，不加载模型。"""

import unittest
from pathlib import Path
from runpy import run_path

_DATA = run_path(str(Path(__file__).resolve().parents[1] / "natlife" / "dialogue_holdout.py"))
HOLDOUT = _DATA["HOLDOUT"]
CHAINS = _DATA["CHAINS"]
LABELS = {
    "lonely",
    "sad",
    "angry",
    "anxious",
    "happy",
    "relieved",
    "listen",
    "advice",
    "silence",
    "deny",
    "reason",
    "repeat",
    "affection",
    "understand",
    "binary",
    "surprise",
    "role_keep",
    "role_exit",
    "identity",
    "companion",
    "greet",
    "other",
    "task_start",
    "task_fail",
    "task_done",
    "imagine",
}


class DialogueHoldoutTest(unittest.TestCase):
    def check_utterance(self, text):
        self.assertIsInstance(text, str)
        self.assertEqual(text, text.strip())
        self.assertRegex(text, r"[一-鿿]")
        self.assertNotRegex(text, r"[a-zA-Z]")

    def test_holdout(self):
        self.assertIsInstance(HOLDOUT, dict)
        self.assertEqual(set(HOLDOUT), LABELS)
        seen = set()
        for label, examples in HOLDOUT.items():
            with self.subTest(label=label):
                self.assertIsInstance(examples, tuple)
                self.assertEqual(len(examples), 6)
                for text in examples:
                    self.check_utterance(text)
                    self.assertNotIn(text, seen)
                    seen.add(text)

    def test_chains(self):
        self.assertIsInstance(CHAINS, list)
        self.assertEqual(len(CHAINS), 20)
        labels = set()
        seen = {text for examples in HOLDOUT.values() for text in examples}
        for index, chain in enumerate(CHAINS):
            with self.subTest(chain=index):
                self.assertIsInstance(chain, tuple)
                self.assertTrue(3 <= len(chain) <= 6)
                for turn in chain:
                    self.assertIsInstance(turn, tuple)
                    self.assertEqual(len(turn), 2)
                    text, label = turn
                    self.check_utterance(text)
                    self.assertNotIn(text, seen)
                    seen.add(text)
                    self.assertIsInstance(label, str)
                    self.assertIn(label, LABELS)
                    labels.add(label)
        self.assertEqual(labels, LABELS)


if __name__ == "__main__":
    unittest.main()
