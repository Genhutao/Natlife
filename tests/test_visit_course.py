from dataclasses import replace
from unittest import TestCase

from natlife.visit_course import UNCERTAIN, Visit, history, repeated
from natlife.visit_eval import key, suite


class HistoryTest(TestCase):
    def test_days(self):
        a = Visit(1, ("梨", "桃"), 0)
        b = replace(a, day=4)
        self.assertEqual(repeated([a] * 10), UNCERTAIN)
        self.assertEqual(repeated([a, b]), "梨")
        self.assertEqual(repeated([a, replace(b, options=("桃", "梨"), positive=1)]), "梨")
        self.assertEqual(repeated([a, replace(b, positive=None)]), UNCERTAIN)
        with self.assertRaises(ValueError):
            repeated([a, b, replace(a, positive=1), replace(b, positive=1)])

    def test_last_event_never_resolves_both(self):
        changed = set()
        for i in range(480):
            a, b = history(i, 65271)
            self.assertEqual(a.question, b.question)
            self.assertEqual(a.events[-1], b.events[-1])
            self.assertNotEqual(a.answer, b.answer)
            self.assertNotIn(a.answer, a.question)
            self.assertNotIn(b.answer, b.question)
            if a.category.startswith("binding"):
                diffs = [n for n, (x, y) in enumerate(zip(a.events, b.events, strict=True)) if x != y]
                self.assertEqual(len(diffs), 1)
                self.assertTrue(all(a.answer in s and b.answer in s for s in a.events[:-1]))
                changed.add(diffs[0])
            if a.category.startswith("spacing"):
                self.assertIn(UNCERTAIN, (a.answer, b.answer))
                for x, y in zip(a.events, b.events, strict=True):
                    self.assertEqual(x.split("，", 1)[1], y.split("，", 1)[1])
        self.assertEqual(changed, {0, 1, 2})

    def test_reserved(self):
        data = suite(273176, 2)
        self.assertEqual(len(data), 60)
        self.assertEqual(len({key(t) for _, p in data for t in p}), 120)
