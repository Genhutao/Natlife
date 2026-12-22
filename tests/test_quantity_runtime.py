"""Quantity integration contracts. The state tests need no local adapter or service."""

import unittest

from natlife.concept_train import ROOT
from natlife.quantity_digits import parse_number, spell
from natlife.quantity_net import Event
from natlife.quantity_runtime import WINDOW, Quantities


class Fixture:
    @staticmethod
    def compute(op, x, y):
        return x + y if op == "plus" else x - y

    @staticmethod
    def render(view, variant=0, **values):
        return values.get("V", values.get("N", view))


def event(op, a="", b="", item="", owner="", other="", unit="枚", note="", mode="event", form="digits"):
    return Event(op, mode, form, (a, b, item, owner, other, unit, note), 0.98, 0.98)


class QuantityStateTests(unittest.TestCase):
    def setUp(self):
        self.engine = Quantities(None, Fixture())
        self.state = None
        self.tick = 0

    def step(self, q, day=1, without=""):
        self.tick += 1
        self.state, out = self.engine.apply(self.state, q, self.tick, day, without=without)
        return out

    def put(self, value="17", owner="甲", item="方片"):
        return self.step(event("set", value, item=item, owner=owner, form="store"))

    def test_chinese_round_trip(self):
        for x in range(10000):
            self.assertEqual(parse_number(spell(x)), x)
        self.assertEqual(parse_number("两百零九"), 209)
        self.assertEqual(parse_number("０１２"), 12)
        for q in ("", "一个", "-5", "123456789", "二十百", "半", "二点五"):
            self.assertIsNone(parse_number(q))

    def test_multisource_transfer(self):
        self.put()
        self.put("六", "乙")
        out = self.step(event("send", "3", owner="甲", other="乙", form="store"))
        self.assertEqual(out.sources, (1, 2, 3))
        for who, n, ids in (("甲", "14", (1, 3, 4)), ("乙", "9", (2, 3, 5))):
            out = self.step(event("ask", owner=who))
            self.assertEqual((out.text, out.sources), (n, ids))

    def test_atomic_negative(self):
        self.put()
        self.put("6", "乙")
        prior = self.state.facts
        self.assertEqual(self.step(event("receive", "8", owner="甲", other="乙")).action, "impossible")
        self.assertEqual(self.state.facts, prior)
        self.assertEqual(self.step(event("ask", item="方片")).action, "ambiguous")

    def test_missing_party_is_not_zero(self):
        self.put()
        self.step(event("send", "4", owner="甲", other="乙"))
        self.assertEqual(self.step(event("ask", owner="乙")).action, "unknown")
        self.assertEqual(self.step(event("ask", owner="甲")).text, "13")

    def test_scope_and_forgetting(self):
        self.put()
        self.assertEqual(self.step(event("plus", "3", mode="hypothesis")).text, "20")
        self.assertEqual(self.step(event("ask", owner="甲")).text, "17")
        self.put("8")
        self.assertEqual(self.step(event("ask", owner="甲")).sources, (4, 5))
        self.tick += WINDOW
        self.step(event("ask", owner="甲"))
        self.assertFalse(self.state.facts)
        self.put()
        self.step(None, day=2)
        self.assertFalse(self.state.facts)

    def test_cue_controls(self):
        self.put()
        self.assertEqual(self.step(event("plus", "3"), without="focus").action, "unknown")
        self.assertEqual(self.step(event("ask")).text, "17")
        self.assertIsNone(self.step(event("note", unit="", note="路面湿滑", form="normal")))
        self.assertIsNone(self.step(None))
        remembered = self.step(event("recall", unit="", form="normal"))
        self.assertEqual((remembered.text, remembered.sources), ("路面湿滑", (4, 6)))
        self.assertIsNone(self.step(event("recall", unit="", form="normal"), without="memory"))
        self.assertFalse(self.state.facts)

    def test_ignore_bad_span_and_wrong_unit(self):
        self.put()
        prior = self.state.facts
        self.assertIsNone(self.step(event("plus", "2")._replace(alignment=0.10)))
        self.assertEqual(self.step(event("minus", "4", unit="本")).action, "unknown")
        self.assertEqual(self.state.facts, prior)
        self.assertIsNone(self.engine.step(self.state, "x" * 130, 9, 1)[1])


@unittest.skipUnless(
    (ROOT / "adapters" / "n1_quantity_machine.pt").exists(), "requires local digit head"
)
class LiveMachineTests(unittest.TestCase):
    def test_learned_transitions_are_verified(self):
        from natlife.quantity_machine import Machine

        live = Machine.load()
        self.assertEqual(live.compute("plus", 99, 2), 101)
        self.assertEqual(live.compute("minus", 0, 654), -654)
        self.assertEqual(live.compute("times", 703, 98), 68894)
        self.assertEqual(live.compute("split", 68894, 703), 98)
        self.assertIsNone(live.compute("split", 656, 0))
        self.assertIsNone(live.compute("split", 656, 3))
        live.table[9, 2, 0, 0] = [0, 1]
        self.assertIsNone(live.compute("plus", 99, 2))


if __name__ == "__main__":
    unittest.main()
