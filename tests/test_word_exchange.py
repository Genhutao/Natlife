"""No user transcripts or weights are required for these evidence invariants."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as Box

import torch

from natlife.joint_session import Notion
from natlife.word_acting import CONTACT, MOTION, Trace, attend, features
from natlife.word_exchange_course import label
from natlife.word_exchange_session import examples, prototype
from natlife.word_sound_units import Units, clean


def n(t, **kw):
    return Notion(t, 20 + t, "cat", "talk", **kw)


class Provenance(unittest.TestCase):
    def test_mentioned_is_not_performed(self):
        phrase = n(2, prototype="bark")
        e = examples((phrase, n(3, vocal_query=True)), 4, 31, 0)
        self.assertEqual(e.kind, "quote")
        self.assertIsNone(e.action)
        self.assertIsNone(e.root)
        self.assertEqual(label("from_action_2", True, e.kind, False)[0], "ask")
        self.assertEqual(label("follow_2", True, e.kind, False)[:3], ("imitate", "quote", "twice"))

    def test_both_orders(self):
        for q, s, which in ((3, 4, "action_new"), (4, 3, "quote_new")):
            rows = tuple(
                sorted((n(q, prototype="bark"), n(s, sound="quack", origin=s)), key=lambda x: x.turn)
            )
            e = examples(rows, 5, 35, 0)
            self.assertEqual(e.kind, which)
            self.assertEqual((e.quote.turn, e.action.turn, e.root.turn), (q, s, s))
            self.assertEqual(label("from_action_2", True, e.kind, False)[1], "action")
            self.assertEqual(label("from_quote_1", True, e.kind, False)[1], "quote")

    def test_no_crossing_barriers(self):
        q = n(1, prototype="bark")
        for other in [n(2), n(3, axis="sound"), n(2, vocal_query=True, revoked=True)]:
            self.assertEqual(examples((q, other), other.turn + 1, 32, 0).kind, "empty")
        self.assertEqual(examples((q,), 2, 171, 0).kind, "empty")
        self.assertEqual(examples((q,), 2, 20, 0).kind, "empty")
        self.assertEqual(examples((q,), 2, 22, 1).kind, "empty")

    def test_continued_action_keeps_age(self):
        a = n(1, sound="meow", origin=1)
        b = n(3, sound="meow", origin=1)
        self.assertEqual(examples((a, n(2, axis="sound"), b), 4, 30, 0).root, a)
        self.assertIsNone(examples((a, n(2, axis="sound"), b), 4, 171, 0).action)
        self.assertIsNone(
            examples((a, n(2, axis="sound"), b, n(4, axis="count"), n(5, axis="count")), 6, 38, 0).action
        )
        self.assertIsNone(examples((replace(a, revoked=True), b), 4, 30, 0).action)

    def test_only_delivered_quotations_can_teach(self):
        r = Box(read=lambda text, quoted: Box(action="example", source="bark"))
        c = Box(system=Box(exchange=r))
        msg = dict(style="verbatim", outgoing=True, ended=True, text="exemplar")
        self.assertEqual(prototype(c, msg), "bark")
        for patch in [
            dict(outgoing=False),
            dict(ended=False),
            dict(corrected=True),
            dict(style="imitation"),
            dict(style="word_use", operation={"intent": "my_name"}),
        ]:
            self.assertFalse(prototype(c, dict(msg, **patch)))

    def test_nonlinguistic_state_fades(self):
        event = n(3, gesture=Trace("tap", (0.65, 0.16, 0.85)))
        x = features("play", (event,), 23.0, 4)
        y = features("play", (event,), 120.0, 6)
        j = len(CONTACT)
        self.assertGreater(x[0, j], y[0, j])
        m = MOTION.index("tap") - len(MOTION)
        self.assertLess(float(y[0, m]), float(x[0, m]))
        self.assertEqual(attend((event,), 203.0, 4), ())
        self.assertEqual(attend((event,), 24.0, 10), ())
        self.assertEqual(attend((replace(event, revoked=True),), 24.0, 4), ())
        self.assertEqual(attend((event, n(4)), 25.0, 5), (event,))

    def test_punctuation_invariance_without_erasing_letters(self):
        self.assertEqual(clean(" ！汪，汪～！ "), "汪汪")
        reader = Units(["喵", "汪", "嘎", "我"])
        ids = reader.encode(["喵", "喵！", "喵喵～", "我喵", "我喵！", "喵汪", "！"])
        self.assertTrue(torch.equal(ids[0], ids[1]) and torch.equal(ids[0], ids[2]))
        self.assertTrue(torch.equal(ids[3], ids[4]))
        self.assertEqual(len(torch.unique(ids, dim=0)), 4)

    def test_quoted_never_executes(self):
        for k in (
            "follow_1",
            "from_quote_3",
            "from_action_2",
            "repair",
            "lively",
            "gentle",
            "heard",
            "how_many",
        ):
            self.assertEqual(label(k, True, "action_new", True), ("none",) * 4)
        self.assertEqual(label("meow", True, "action_new", True)[0], "example")
        self.assertEqual(label("meow", True, "action_new", False)[0], "join")
        self.assertEqual(label("meow", False, "action_new", False)[0], "none")
