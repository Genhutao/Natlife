"""Distillation invariants without network, keys, chat records, or weights."""

import json
import unittest
from random import Random

from natlife import native_pattern_narrative as n
from natlife.native_pattern_archive import skeleton, split
from natlife.native_pattern_teacher import extract, form_task, spec, surface_ok


def demo(k):
    examples = []
    for i, (mode, keys) in enumerate(spec(k)):
        terms = "".join("【" + x + "】" for x in (keys[::-1] if i == 5 else keys))
        examples.append(
            "甲乙丙丁戊己庚辛壬癸子丑寅"[i]
            + "这句话"
            + terms
            + ("？" if mode in ("habit", "latest") else "。")
        )
    return examples


class TestSyntheticTeacher(unittest.TestCase):
    def test_rebind_and_hide(self):
        for k in range(5):
            task = n.form_task(k, 82)
            self.assertEqual(task.uid, n.form_task(k, 82).uid)
            surfaces = demo(k)
            fields = n.variables(k, 82)
            plain = [n.render(s, fields) for s in surfaces]
            filled = n.extract(task, json.dumps(plain))
            self.assertEqual(len(filled), 13)
            review = n.review_task(k, 82, filled)
            q, variables = n.mixed(k, 82, filled)
            self.assertNotEqual([p[0] for p in q], list(range(13)))
            self.assertEqual(json.loads(review.messages[1]["content"]), [s for _, s in q])
            gold = [n.expected(k, j, variables) for j, _ in q]
            grades = n.parse_review(review, json.dumps(gold))
            self.assertEqual(sorted(n.accepted_rows(k, 82, filled, grades)), list(enumerate(surfaces)))
            grades[1] = "疑"
            self.assertNotIn(q[1][0], dict(n.accepted_rows(k, 82, filled, grades)))

    def test_malformed(self):
        for s in (
            "错【人】了【人】",
            "李华把【人】给我",
            "错误【人】【乙】",
            "【甲】8个",
            "【甲】<tag>",
            "【甲】X",
            None,
            {},
        ):
            self.assertFalse(surface_ok(s, "甲"))
        for s in ("", "[]", "{}", '["垃圾"]'):
            with self.assertRaises(ValueError):
                n.extract(n.form_task(0, 123), s)
        task = form_task(3, 78)
        rows = demo(3)
        self.assertEqual(len(extract(task, json.dumps(rows))), 13)
        self.assertFalse(surface_ok("这件事是真的吗？", "甲"))
        for i in range(7):
            rows[i] = "没有有效线索"
        with self.assertRaises(ValueError):
            extract(task, json.dumps(rows))

    def test_no_order_leakage(self):
        samples = [
            (1, 1, "【人】说【甲】好吃！"),
            (1, 0, "【人】说【甲】好吃。"),
            (2, 2, "【人】说【甲】好吃！"),
            (0, 10, "风大了。"),
            (4, 10, "风大了！"),
            (2, 1, "【人】说【甲】不累。"),
        ]
        first, meta = split(samples)
        Random(123).shuffle(samples)
        self.assertEqual(first, split(samples)[0])
        self.assertEqual(len(first), 2)
        self.assertEqual(meta["conflicting"], 1)
        self.assertEqual(len({skeleton(s) for _, _, _, s in first}), len(first))

    def test_contract(self):
        for serial in range(1000):
            fields = n.variables(serial, 36571)
            self.assertEqual(len(set(fields.values())), 4)
            self.assertEqual(n.form_task(serial, 36571).family, n.TOPICS[serial % 5])
