"""Validate the paired conversations without importing the application."""

import random
import runpy
import unittest
from collections import Counter
from pathlib import Path


_path = Path(__file__).resolve().parents[1] / "natlife" / "path_holdout.py"
_data = runpy.run_path(str(_path))
cases = _data["cases"]

# The linking vocabularies let us reconstruct the path independently of the
# generator's source labels, including when a later hop was mentioned earlier.
_PATHS = {
    ("where", "where"): ("_CONTAINERS", "_ROOMS"),
    ("parcel", "emotion"): ("_PEOPLE", "_MOODS"),
    ("parcel", "where"): ("_PEOPLE", "_VENUES"),
    ("intention", "emotion"): ("_PEOPLE", "_MOODS"),
    ("heard", "emotion"): ("_PEOPLE", "_MOODS"),
    ("scene", "emotion"): ("_PARTS", "_MOODS"),
    ("meal", "where"): ("_SNACKS", "_STORAGE"),
    ("preference", "intention"): ("_HOBBIES", "_PEOPLE"),
    ("preference", "intention", "emotion"): ("_HOBBIES", "_PEOPLE", "_MOODS"),
}


class PathHoldoutTests(unittest.TestCase):
    def test_balance_and_phrasings(self):
        rows = cases()
        self.assertEqual(rows, cases(seed=783409, repeats=3))
        self.assertEqual(Counter(row["fields"] for row in rows), {key: 3 for key in _PATHS})
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        for fields in _PATHS:
            group = [row for row in rows if row["fields"] == fields]
            stems = set()
            for row in group:
                text = row["question"]
                for slot in ("subject", "condition"):
                    if row[slot]:
                        text = text.replace(row[slot], "_")
                stems.add(text)
            self.assertEqual(len(stems), 3, fields)
            if group[0]["subject"]:
                self.assertEqual(len({row["subject"] for row in group}), 3, fields)
            self.assertEqual(len({w["answer"] for row in group for w in row["worlds"]}), 6)

    def test_seed_and_rounds(self):
        state = random.getstate()
        first = cases(seed=123, repeats=2)
        more = cases(seed=123, repeats=8)
        self.assertEqual(len(first), 18)
        self.assertEqual(first, more[:18])
        self.assertNotEqual(first, cases(seed=124, repeats=2))
        self.assertEqual(state, random.getstate())
        self.assertEqual(cases(repeats=0), [])
        with self.assertRaises(ValueError):
            cases(repeats=-1)
        first[0]["worlds"][0].clear()
        self.assertEqual(cases(seed=123, repeats=2), more[:18])

    def test_schema_and_context(self):
        for row in cases():
            with self.subTest(case=row["id"]):
                self.assertEqual(set(row), {
                    "id", "category", "fields", "subject", "condition", "question", "worlds",
                })
                fields = row["fields"]
                for key in ("id", "category", "subject", "condition", "question"):
                    self.assertIsInstance(row[key], str)
                self.assertIsInstance(fields, tuple)
                self.assertEqual(row["category"], "_".join(fields))
                self.assertEqual(bool(row["subject"]), fields[0] not in {"preference", "scene"})
                self.assertEqual(bool(row["condition"]), fields[0] == "heard")
                self.assertTrue(row["question"].endswith("？"))
                self.assertIsInstance(row["worlds"], tuple)
                self.assertEqual(len(row["worlds"]), 2)
                for world in row["worlds"]:
                    self.assertEqual(set(world), {"events", "sources", "answer"})
                    events, sources = world["events"], world["sources"]
                    self.assertIsInstance(events, tuple)
                    self.assertIsInstance(sources, tuple)
                    self.assertEqual(len(set(events)), len(events))
                    self.assertEqual(len(sources), len(fields))
                    self.assertEqual(len(set(sources)), len(fields))
                    self.assertIn(len(events) - len(sources), (2, 3, 4))
                    for source in sources:
                        self.assertIs(type(source), int)
                        self.assertTrue(1 <= source <= len(events))
                    for text in (*events, row["question"]):
                        self.assertIsInstance(text, str)
                        self.assertTrue(0 < len(text) < 70)
                    for slot in ("subject", "condition"):
                        self.assertIn(row[slot], row["question"])
                        self.assertIn(row[slot], events[sources[0] - 1])

    def _trace(self, row, world):
        events, sources = world["events"], world["sources"]
        first = row["fields"][0]
        if first in {"preference", "scene"}:
            # These paths have no supplied subject. Only the first assertion
            # is about my own preference or the part assigned to the listener.
            if first == "preference":
                starts = [i for i, text in enumerate(events, 1)
                          if "我" in text and "表妹" not in text and ("爱好" in text or "最" in text)]
            else:
                starts = [i for i, text in enumerate(events, 1)
                          if "你" in text and "搭戏" not in text]
        else:
            starts = [i for i, text in enumerate(events, 1)
                      if row["subject"] in text and row["condition"] in text]
            if first == "heard":
                self.assertEqual(sum(row["subject"] in text for text in events), 2)
        self.assertEqual(starts, [sources[0]])
        used = set()
        turn = starts[0]
        links = []
        for hop, bank in enumerate(_PATHS[row["fields"]]):
            self.assertEqual(turn, sources[hop])
            used.add(turn)
            hits = [word for word in _data[bank] if word in events[turn - 1]]
            self.assertEqual(len(hits), 1)
            link = hits[0]
            self.assertNotIn(link, row["question"])
            links.append(link)
            if hop + 1 < len(sources):
                following = [i for i, text in enumerate(events, 1) if i not in used and link in text]
                self.assertEqual(len(following), 1)
                turn = following[0]
        self.assertEqual(links[-1], world["answer"])
        self.assertEqual(sum(text.count(world["answer"]) for text in events), 1)
        return links

    def test_paths_and_counterfactual_edits(self):
        for seed in (783409, *range(24)):
            for row in cases(seed=seed, repeats=7):
                with self.subTest(seed=seed, case=row["id"]):
                    a, b = row["worlds"]
                    left, right = self._trace(row, a), self._trace(row, b)
                    self.assertNotEqual(a["answer"], b["answer"])
                    self.assertEqual(len(a["events"]), len(b["events"]))
                    changes = [i for i, (x, y) in enumerate(zip(a["events"], b["events"]), 1)
                               if x != y]
                    self.assertEqual(len(changes), 1)
                    if a["sources"] == b["sources"]:
                        self.assertEqual(changes[0], a["sources"][-1])
                        self.assertEqual(left[:-1], right[:-1])
                        hop = -1
                    else:
                        self.assertEqual(changes[0], 1)
                        self.assertEqual(a["sources"][0], 1)
                        self.assertEqual(b["sources"][0], 1)
                        self.assertTrue(set(a["sources"][1:]).isdisjoint(b["sources"][1:]))
                        self.assertIn(a["answer"], b["events"][a["sources"][-1] - 1])
                        self.assertIn(b["answer"], a["events"][b["sources"][-1] - 1])
                        hop = 0
                    pos = changes[0] - 1
                    self.assertEqual(a["events"][pos].replace(left[hop], "_"),
                                     b["events"][pos].replace(right[hop], "_"))

    def test_first_and_last_hop_edits_both_present(self):
        counts = Counter()
        reordered = False
        for row in cases():
            a, b = row["worlds"]
            if a["sources"] != b["sources"]:
                counts[row["fields"]] += 1
            if a["sources"] != tuple(sorted(a["sources"])):
                reordered = True
        self.assertTrue(reordered)
        self.assertLessEqual(abs(2 * sum(counts.values()) - len(cases())), 1)
        for fields in _PATHS:
            self.assertIn(counts[fields], (1, 2))


if __name__ == "__main__":
    unittest.main()
