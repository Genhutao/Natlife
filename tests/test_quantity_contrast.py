"""Structural regression tests for synthetic contrasts and holdout scoring."""

import unittest
from random import Random

from natlife.quantity_contrast import batch, pair
from natlife.quantity_holdout import BASE, check, trials
from natlife.quantity_net import SLOTS, Event
from natlife.quantity_runtime import Quantities


def slots(row):
    return {
        k: row.text[a - 1 : b] if a else ""
        for k, a, b in zip(SLOTS, row.spans[::2], row.spans[1::2], strict=True)
    }


class ContrastTests(unittest.TestCase):
    def test_pairs(self):
        r = Random(11647)
        count = {"motion": 0, "location": 0, "transfer": 0}
        for _ in range(1500):
            left, right = pair(r)
            for row in (left, right):
                self.assertLessEqual(len(row.text), 90)
                for a, b in zip(row.spans[::2], row.spans[1::2], strict=True):
                    self.assertTrue(a == b == 0 or 1 <= a <= b <= len(row.text))
            x, y = slots(left), slots(right)
            if left.op == "send":
                count["transfer"] += 1
                self.assertEqual(right.op, "receive")
                self.assertEqual(x, {**y, "owner": y["other"], "other": y["owner"]})
                for row in (left, right):
                    self.assertLess(row.spans[6], row.spans[8])
            elif left.op == "plus" and right.op == "minus":
                count["motion"] += 1
                self.assertEqual(x, y)
                self.assertEqual(left.form, right.form)
            elif left.op == right.op and left.op in ("set", "plus", "minus"):
                count["location"] += 1
                self.assertEqual({**x, "owner": ""}, y)
        self.assertTrue(all(count.values()))
        self.assertEqual(len(batch(r, 35)), 35)

    def test_holdout_transfer_oracle(self):
        class Machine:
            @staticmethod
            def compute(op, a, b):
                return a + b if op == "plus" else a - b

            @staticmethod
            def render(view, variant=0, **values):
                return values.get("V", view)

        engine = Quantities(None, Machine())
        for group, steps in trials(repeat=1):
            if group not in ("gift", "borrow"):
                continue
            state = BASE
            (p, item, unit, x, _), (q, _, _, _, _) = steps[1].facts
            for i, step in enumerate(steps):
                if i < 2:
                    who, _, _, n, _ = step.facts[-1]
                    op, other, form = "set", "", "store"
                elif i == 2:
                    op, who, other = (
                        ("send", p, q) if group == "gift" else ("receive", q, p)
                    )
                    n, form = x - step.facts[0][3], "store"
                else:
                    op, who, other, n, form = (
                        "ask",
                        step.facts[i - 3][0],
                        "",
                        "",
                        "digits",
                    )
                fields = (str(n), "", item, who, other, unit, "")
                e = Event(op, "event", form, fields, 1.0, 1.0)
                state, out = engine.apply(state, e, 5 + i, BASE.day)
                self.assertEqual(check(step, state, out), "")
