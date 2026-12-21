"""Check annotation structure without running a learner or seeing training data."""

import unittest
from collections import Counter

from natlife.grounding_probes import PROBES, Probe


class GroundingProbes(unittest.TestCase):
    def test_inventory(self):
        self.assertIsInstance(PROBES, tuple)
        self.assertGreaterEqual(len(PROBES), 36)
        self.assertEqual(len({p.key for p in PROBES}), len(PROBES))
        self.assertEqual(len({p.question for p in PROBES}), len(PROBES))
        self.assertEqual(len({p.turns for p in PROBES}), len(PROBES))
        counts = Counter(p.category for p in PROBES)
        self.assertEqual(set(counts), {"hop", "revision", "missing", "simple"})
        self.assertGreaterEqual(counts["hop"], 16)
        self.assertGreaterEqual(counts["revision"], 12)
        self.assertGreaterEqual(counts["missing"], 6)

    def test_single_unambiguous_source_span(self):
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertIsInstance(p, Probe)
                self.assertRegex(p.key, r"^[a-z][a-z_0-9]*$")
                self.assertIsInstance(p.turns, tuple)
                self.assertTrue(3 <= len(p.turns) <= 9)
                self.assertTrue(p.question.endswith("？"))
                for message in (*p.turns, p.question):
                    self.assertTrue(message and message == message.strip())
                    self.assertLessEqual(len(message), 76)
                if p.category == "missing":
                    self.assertEqual((p.answer, p.source, p.via), ("", 0, ()))
                    continue
                self.assertRegex(p.answer, r"^[一-鿿]{1,10}$")
                self.assertNotIn(p.answer, p.question)
                self.assertTrue(1 <= p.source <= len(p.turns))
                self.assertIn(p.answer, p.turns[p.source - 1])
                self.assertEqual(sum(text.count(p.answer) for text in p.turns), 1)

    def test_independent_evidence(self):
        hops = []
        for p in PROBES:
            with self.subTest(key=p.key):
                self.assertIsInstance(p.via, tuple)
                self.assertEqual(p.via, tuple(sorted(set(p.via))))
                self.assertNotIn(p.source, p.via)
                self.assertTrue(all(1 <= t <= len(p.turns) for t in p.via))
                if p.category == "hop":
                    self.assertTrue(p.via)
                    hops.append(p)
                elif p.category == "simple":
                    self.assertFalse(p.via)
        # Source positions vary. A later utterance can also disambiguate an earlier one.
        self.assertTrue(any(p.source < min(p.via) for p in hops))
        self.assertTrue(any(p.source > max(p.via) for p in hops))
        self.assertTrue(any(min(p.via) < p.source < max(p.via) for p in hops))
        self.assertGreaterEqual(sum(len(p.via) >= 2 for p in hops), 6)


if __name__ == "__main__":
    unittest.main()
