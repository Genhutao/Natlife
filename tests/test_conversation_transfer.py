from types import SimpleNamespace
from unittest import TestCase

from natlife.conversation_transfer_eval import correct, scenarios


class AttributionTest(TestCase):
    def test_counterfactual(self):
        pairs = list(scenarios())
        self.assertEqual(len(pairs), 16)
        for (_, _, left, qs), (_, _, right, ps) in zip(pairs[::2], pairs[1::2], strict=True):
            self.assertEqual(left[2:], right[2:])
            self.assertNotEqual(left[:2], right[:2])
            self.assertEqual([q.text for q in qs], [q.text for q in ps])
            self.assertNotEqual(qs[0].support, ps[0].support)
            self.assertEqual(qs[0].support[:1], qs[5].support)
            self.assertEqual(qs[6].support, ps[6].support)

    def test_any_one_source_is_not_enough(self):
        q = next(scenarios())[-1][0]
        read = SimpleNamespace(
            text="、".join(q.mentions), sources=q.support, status="closest", committed=False
        )
        self.assertTrue(correct(q, read))
        read.sources = q.support[:1]
        self.assertFalse(correct(q, read))
        read.sources = q.support
        read.text = q.mentions[0]
        self.assertFalse(correct(q, read))
