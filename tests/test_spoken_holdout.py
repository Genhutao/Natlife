"""Check the benchmark in isolation, without importing the application."""

import random
import runpy
import unittest
from collections import Counter
from pathlib import Path


_source = Path(__file__).resolve().parents[1] / "natlife" / "spoken_holdout.py"
_holdout = runpy.run_path(str(_source))
cases = _holdout["cases"]
negatives = _holdout["negatives"]

_CATEGORIES = {
    "where", "update", "verify", "route", "parcel", "emotion",
    "heard", "meal", "preference", "scene", "intention", "choice",
}
_FIELDS = {"id", "category", "events", "question", "answers", "subject", "condition"}


class SpokenHoldoutTests(unittest.TestCase):
    def test_default_balance_and_variation(self):
        rows = cases()
        self.assertEqual(rows, cases(seed=821795, repeats=3))
        self.assertEqual(Counter(row["category"] for row in rows),
                         {category: 3 for category in _CATEGORIES})
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({event for row in rows for event in row["events"]}), 72)
        for category in _CATEGORIES:
            group = [row for row in rows if row["category"] == category]
            questions = set()
            for row in group:
                question = row["question"]
                for field in ("subject", "condition"):
                    if row[field]:
                        question = question.replace(row[field], "_")
                questions.add(question)
            self.assertEqual(len(questions), 3, category)
            if group[0]["subject"]:
                self.assertEqual(len({row["subject"] for row in group}), 3, category)

    def test_seed_and_repeat_controls(self):
        original = random.getstate()
        short = cases(seed=17, repeats=2)
        long = cases(seed=17, repeats=8)
        self.assertEqual(len(short), 24)
        self.assertEqual(len(long), 96)
        self.assertEqual(short, long[:len(short)])
        self.assertEqual(len({row["id"] for row in long}), len(long))
        self.assertNotEqual(short, cases(seed=18, repeats=2))
        self.assertEqual(random.getstate(), original)
        self.assertEqual(cases(repeats=0), [])
        with self.assertRaises(ValueError):
            cases(repeats=-1)

    def test_exact_counterfactual_pairs(self):
        for seed in (821795, *range(32)):
            for row in cases(seed=seed, repeats=7):
                with self.subTest(seed=seed, case=row["id"]):
                    self.assertEqual(set(row), _FIELDS)
                    for key in ("id", "category", "question", "subject", "condition"):
                        self.assertIsInstance(row[key], str)
                    self.assertTrue(row["id"])
                    self.assertIn(row["category"], _CATEGORIES)
                    self.assertTrue(row["question"].endswith("？"))
                    self.assertLess(len(row["question"]), 70)
                    events, answers = row["events"], row["answers"]
                    for pair in (events, answers):
                        self.assertIsInstance(pair, list)
                        self.assertEqual(len(pair), 2)
                        self.assertNotEqual(pair[0], pair[1])
                    for index, (event, answer) in enumerate(zip(events, answers)):
                        self.assertIsInstance(event, str)
                        self.assertIsInstance(answer, str)
                        self.assertTrue(answer.strip())
                        self.assertLess(len(event), 70)
                        self.assertEqual(event.count(answer), 1)
                        self.assertNotIn(answer, events[1 - index])
                        self.assertNotIn(answer, row["question"])
                    self.assertEqual(events[0].replace(answers[0], "_"),
                                     events[1].replace(answers[1], "_"))

    def test_entity_and_condition_scope(self):
        for row in cases():
            with self.subTest(case=row["id"]):
                category = row["category"]
                self.assertEqual(bool(row["condition"]), category == "heard")
                self.assertEqual(bool(row["subject"]),
                                 category not in {"preference", "scene", "choice"})
                for field in ("subject", "condition"):
                    if row[field]:
                        for text in [*row["events"], row["question"]]:
                            self.assertIn(row[field], text)
                if category == "meal":
                    self.assertRegex(row["subject"], r"^(?:.+天|.+周.)(?:早上|中午|晚上)$")

    def test_negative_utterances(self):
        texts = negatives()
        self.assertIsInstance(texts, list)
        self.assertGreaterEqual(len(texts), 32)
        self.assertEqual(len(texts), len(set(texts)))
        self.assertTrue(any(text.endswith("？") for text in texts))
        self.assertTrue(any(text.endswith("。") for text in texts))
        positive = {text for row in cases() for text in [*row["events"], row["question"]]}
        self.assertTrue(positive.isdisjoint(texts))
        for text in texts:
            self.assertIsInstance(text, str)
            self.assertTrue(text.strip())
            self.assertLess(len(text), 70)

    def test_no_shared_mutable_records(self):
        expected = cases()
        trial = cases()
        trial[0]["events"].clear()
        trial[1]["answers"].clear()
        self.assertEqual(expected, cases())
        texts = negatives()
        texts.clear()
        self.assertTrue(negatives())


if __name__ == "__main__":
    unittest.main()
