"""Annotation checks for independent participant and transfer events."""

import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, fields

from natlife.participant_probes import PROBES, Probe


class ParticipantProbes(unittest.TestCase):
    def test_structure(self):
        self.assertIsInstance(PROBES, tuple)
        self.assertGreaterEqual(len(PROBES), 40)
        self.assertEqual(
            tuple(f.name for f in fields(Probe)),
            ("key", "turns", "question", "answer", "source", "category"),
        )
        with self.assertRaises(FrozenInstanceError):
            PROBES[0].source = 0
        for field in ("key", "turns", "question"):
            self.assertEqual(len({getattr(p, field) for p in PROBES}), len(PROBES))
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertIsInstance(p, Probe)
                self.assertRegex(p.key, r"^[a-z0-9_]+$")
                self.assertIsInstance(p.turns, tuple)
                self.assertTrue(2 <= len(p.turns) <= 8)
                self.assertTrue(p.question.endswith("？"))
                for line in (*p.turns, p.question):
                    self.assertTrue(line and line == line.strip())
                    self.assertLessEqual(len(line), 76)

    def test_sources_in_user_perspective(self):
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertIs(type(p.source), int)
                if p.category == "missing":
                    self.assertEqual((p.answer, p.source), ("", 0))
                    continue
                self.assertRegex(p.answer, r"^[一-鿿]{1,8}$")
                self.assertTrue(1 <= p.source <= len(p.turns))
                user_word = {"我": "你", "你": "我"}.get(p.answer, p.answer)
                self.assertIn(user_word, p.turns[p.source - 1])

    def test_coverage(self):
        tally = Counter(p.category for p in PROBES)
        self.assertEqual(
            set(tally),
            {"gift", "share", "borrow", "entrust", "recommend", "relay", "revision", "missing"},
        )
        self.assertGreaterEqual(min(tally.values()), 5)
        for kind in set(tally) - {"missing"}:
            with self.subTest(category=kind):
                answers = {p.answer for p in PROBES if p.category == kind}
                self.assertTrue({"我", "你"} <= answers)
                self.assertGreaterEqual(len(answers - {"我", "你"}), 2)
        self.assertTrue(any(p.source == 1 and len(p.turns) >= 6 for p in PROBES))
        self.assertTrue(any(p.source >= 5 for p in PROBES))


if __name__ == "__main__":
    unittest.main()
