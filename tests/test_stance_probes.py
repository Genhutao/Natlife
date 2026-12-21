"""Audit the blind annotations without loading a model or a training set."""

import unittest
from collections import Counter
from dataclasses import FrozenInstanceError, fields

from natlife.stance_probes import PROBES, Probe

MOODS = {"neutral", "lonely", "sad", "angry", "anxious", "happy", "relieved"}
INTENTS = {
    "plain",
    "listen",
    "advice",
    "silence",
    "deny",
    "companion",
    "self_feel",
    "affection",
    "understand",
    "see",
    "correct",
    "binary",
}
OWNERS = {"self", "other", "fiction", "unknown"}
CATEGORIES = {
    "self_report",
    "denial",
    "reversal",
    "reported",
    "fiction",
    "mixed",
    "intimacy",
    "followup",
    "ordinary",
}


class StanceProbes(unittest.TestCase):
    def test_shape_and_uniqueness(self):
        self.assertIsInstance(PROBES, tuple)
        self.assertTrue(60 <= len(PROBES) <= 96)
        self.assertEqual(
            tuple(f.name for f in fields(Probe)),
            ("key", "text", "mood", "intent", "owner", "category"),
        )
        with self.assertRaises(FrozenInstanceError):
            PROBES[0].key = "changed"
        self.assertEqual(len({p.key for p in PROBES}), len(PROBES))
        self.assertEqual(len({p.text.rstrip("。！？") for p in PROBES}), len(PROBES))
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertIsInstance(p, Probe)
                for f in fields(p):
                    s = getattr(p, f.name)
                    self.assertIsInstance(s, str)
                    self.assertTrue(s and s == s.strip())
                self.assertRegex(p.key, r"^[a-z0-9_]+$")
                self.assertLessEqual(len(p.text), 76)
                self.assertRegex(p.text, r"^[^。！？\n\r]+[。！？]$")

    def test_domains_and_coverage(self):
        for field, labels in (
            ("mood", MOODS),
            ("intent", INTENTS),
            ("owner", OWNERS),
            ("category", CATEGORIES),
        ):
            with self.subTest(field=field):
                tally = Counter(getattr(p, field) for p in PROBES)
                self.assertEqual(set(tally), labels)
                self.assertGreaterEqual(min(tally.values()), 2)
        for category in ("self_report", "reversal", "mixed"):
            with self.subTest(category=category):
                examples = [p for p in PROBES if p.category == category]
                self.assertEqual({p.mood for p in examples}, MOODS - {"neutral"})
        self.assertEqual(
            {p.intent for p in PROBES if p.category == "mixed"},
            {"listen", "advice", "silence", "companion"},
        )

    def test_current_feelings_only(self):
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertEqual(p.owner == "self", p.mood != "neutral")
                if p.category in ("self_report", "reversal", "mixed"):
                    self.assertEqual(p.owner, "self")
                elif p.category == "reported":
                    self.assertEqual(p.owner, "other")
                elif p.category == "fiction":
                    self.assertEqual(p.owner, "fiction")
                else:
                    self.assertEqual(p.owner, "unknown")
                if p.category == "denial":
                    self.assertEqual(p.intent, "deny")
                if p.category in ("self_report", "reported", "fiction", "reversal", "ordinary"):
                    self.assertEqual(p.intent, "plain")


if __name__ == "__main__":
    unittest.main()
