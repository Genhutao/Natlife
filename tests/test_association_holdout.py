"""Check conversation structure and recover each chain using visible spans."""

import random
import runpy
import unittest
from collections import Counter
from pathlib import Path


_module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "natlife" / "association_holdout.py"))
cases = _module["cases"]
_CATEGORIES = {
    "where_where", "parcel_emotion", "parcel_where", "intention_emotion",
    "heard_emotion", "scene_emotion", "meal_where", "preference_intention",
    "preference_intention_emotion",
}


class AssociationTests(unittest.TestCase):
    def test_default_distribution(self):
        rows = cases()
        self.assertEqual(rows, cases(seed=861053, repeats=2))
        self.assertEqual(len(set(row["id"] for row in rows)), 18)
        self.assertEqual(Counter(row["category"] for row in rows), {k: 2 for k in _CATEGORIES})
        for category in _CATEGORIES:
            pair = [row for row in rows if row["category"] == category]
            stems = set()
            edits = set()
            for row in pair:
                q = row["question"]
                for attr in ("subject", "condition"):
                    if row[attr]:
                        q = q.replace(row[attr], "_")
                stems.add(q)
                left, right = row["worlds"]
                edits.add(left["sources"] == right["sources"])
            self.assertEqual(len(stems), 2)
            self.assertEqual(edits, {True, False})
            self.assertEqual(len({w["answer"] for r in pair for w in r["worlds"]}), 4)
            if pair[0]["subject"]:
                self.assertNotEqual(pair[0]["subject"], pair[1]["subject"])

    def test_generation_is_local(self):
        state = random.getstate()
        first = cases(8, 1)
        more = cases(8, 6)
        self.assertEqual(first, more[:9])
        self.assertNotEqual(first, cases(9, 1))
        self.assertEqual(len({row["id"] for row in more}), 54)
        self.assertEqual(random.getstate(), state)
        first[0]["worlds"][0].clear()
        self.assertEqual(cases(8, 1), more[:9])
        self.assertEqual(cases(repeats=0), [])
        with self.assertRaises(ValueError):
            cases(repeats=-1)

    def _check_world(self, row, world):
        self.assertEqual(set(world), {"events", "sources", "answer"})
        texts, sources, answer = world["events"], world["sources"], world["answer"]
        self.assertIsInstance(texts, tuple)
        self.assertIsInstance(sources, tuple)
        self.assertEqual(len(set(texts)), len(texts))
        self.assertGreaterEqual(len(texts) - len(sources), 2)
        self.assertEqual(len(sources), len(row["fields"]))
        self.assertEqual(len(set(sources)), len(sources))
        self.assertTrue(all(type(i) is int and 1 <= i <= len(texts) for i in sources))
        self.assertTrue(all(0 < len(t) < 70 and t.endswith("。") for t in texts))
        self.assertNotIn(answer, row["question"])
        self.assertEqual(sum(t.count(answer) for t in texts), 1)
        self.assertIn(answer, texts[sources[-1] - 1])
        for word in (row["subject"], row["condition"], answer):
            self.assertIsInstance(word, str)
            self.assertFalse(word.startswith(("那", "去")))

        # Locate the incoming edge by the question's subject and condition.
        if row["subject"]:
            matches = [i for i, text in enumerate(texts, 1)
                       if row["subject"] in text and row["condition"] in text]
            self.assertEqual(matches, [sources[0]])
        elif row["fields"][0] == "scene":
            self.assertIn("你", texts[sources[0] - 1])
        else:
            self.assertIn("我", texts[sources[0] - 1])
        if row["condition"]:
            self.assertEqual(sum(row["subject"] in t for t in texts), 2)

        # Each intermediate name must point to exactly one other statement.
        _, bridge, outputs, _ = _module["_STORIES"][row["category"]]
        banks = [bridge]
        if len(sources) == 3:
            banks.append(_module["_NAMES"])
        for hop, bank in enumerate(banks):
            text = texts[sources[hop] - 1]
            found = [term for term in bank if term in text]
            self.assertEqual(len(found), 1)
            self.assertNotIn(found[0], row["question"])
            following = [i for i, t in enumerate(texts, 1) if found[0] in t and i != sources[hop]]
            self.assertEqual(following, [sources[hop + 1]])
        self.assertEqual([word for word in outputs if word in texts[sources[-1] - 1]], [answer])

    def test_worlds(self):
        for seed in (861053, *range(20)):
            for row in cases(seed, 6):
                with self.subTest(seed=seed, case=row["id"]):
                    self.assertEqual(set(row), {
                        "id", "category", "fields", "subject", "condition", "question", "worlds",
                    })
                    self.assertIsInstance(row["id"], str)
                    self.assertEqual(row["fields"], tuple(row["category"].split("_")))
                    first = row["fields"][0]
                    self.assertEqual(bool(row["subject"]), first not in {"scene", "preference"})
                    self.assertEqual(bool(row["condition"]), first == "heard")
                    self.assertTrue(row["question"].endswith("？"))
                    self.assertIn(row["subject"], row["question"])
                    self.assertIn(row["condition"], row["question"])
                    self.assertIsInstance(row["worlds"], tuple)
                    left, right = row["worlds"]
                    self._check_world(row, left)
                    self._check_world(row, right)
                    self.assertNotEqual(left["answer"], right["answer"])
                    self.assertEqual(len(left["events"]), len(right["events"]))
                    diffs = [i for i, (a, b) in enumerate(zip(left["events"], right["events"]), 1)
                             if a != b]
                    if left["sources"] != right["sources"]:
                        self.assertEqual(diffs, [1])
                        self.assertEqual(left["sources"][0], 1)
                        self.assertEqual(right["sources"][0], 1)
                        self.assertTrue(set(left["sources"][1:]).isdisjoint(right["sources"][1:]))
                        self.assertIn(left["answer"], right["events"][left["sources"][-1] - 1])
                        self.assertIn(right["answer"], left["events"][right["sources"][-1] - 1])
                    else:
                        self.assertEqual(diffs, [left["sources"][-1]])
                        self.assertEqual(left["events"][diffs[0] - 1].replace(left["answer"], "_"),
                                         right["events"][diffs[0] - 1].replace(right["answer"], "_"))


if __name__ == "__main__":
    unittest.main()
