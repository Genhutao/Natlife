"""Structural controls for teacher generation. No network, weights or real journals."""

import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from natlife import studio_collect as collect
from natlife import studio_forks as forks


def material():
    return [
        dict(u="我们去看帆船。", a="你们约好时间了吗？"),
        dict(u=["这周要排练。", "这周排练取消啦。"], a="船票还没买吧？"),
        dict(u="那出发的事呢？", a=["先排练，改天去吧。", "可以考虑这周动身了。"]),
    ]


class ForkTests(TestCase):
    t = SimpleNamespace(level="3.1", version="fork2")

    def test_balanced(self):
        for start in (0, 24, 48):
            tasks = [forks.shared_task(i, 51) for i in range(start, start + 24)]
            self.assertEqual({t.family for t in tasks}, set(forks.FAMILIES))
            self.assertEqual(len({t.uid for t in tasks}), 24)
            self.assertEqual(tasks[0].uid, forks.shared_task(start, 51).uid)
            self.assertNotEqual(tasks[0].uid, forks.shared_task(start, 52).uid)

    def test_one_distinct_event(self):
        a, b = forks.shared(self.t, json.dumps(material()))
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[-1]["u"], b[-1]["u"])
        self.assertNotEqual(a[-1]["a"], b[-1]["a"])
        self.assertNotEqual(a[1]["u"], b[1]["u"])
        self.assertEqual(a[1]["a"], b[1]["a"])
        for pos, field, value in [
            (0, "u", ["a", "b"]),
            (1, "u", "single"),
            (1, "u", ["玩游戏", "玩游戏！"]),
            (1, "a", ["a", "b"]),
            (2, "a", [1, 2]),
            (2, "a", ["?", "."]),
            (2, "u", ["a", "b"]),
            (0, "oops", 1),
        ]:
            rows = material()
            rows[pos][field] = value
            with self.assertRaises(ValueError):
                forks.shared(self.t, json.dumps(rows))

    def test_blind_alignment(self):
        pair = forks.shared(self.t, json.dumps(material()))
        combinations = set()
        for i in range(24):
            slots = []
            for side in (0, 1):
                t = forks.blind(str(i), i, "travel", 51, pair, side)
                obj = json.loads(t.messages[-1]["content"])
                self.assertEqual(set(obj), {"history", "current", "choices"})
                self.assertEqual(obj["history"], pair[side][:-1])
                self.assertNotIn(pair[1 - side][1]["u"], t.messages[1]["content"])
                k = obj["choices"].index(pair[side][-1]["a"]) + 1
                slots.append(k)

                def check(k):
                    return forks.validate(t, json.dumps(dict(pick=k, turns=[2] if k else [])))["matched"]

                self.assertTrue(check(k))
                self.assertFalse(check(3 - k))
                self.assertFalse(check(0))
            combinations.add(tuple(slots))
        self.assertEqual(len(combinations), 4)

    def test_invalid_review(self):
        pair = forks.shared(self.t, json.dumps(material()))
        t = forks.blind("f0", 0, "travel", 1, pair, 0)
        for k, points in [
            (True, [1]),
            (0, [1]),
            (1, []),
            (2, [3]),
            (3, [1]),
            (1, [1, 1]),
            (1, [True]),
            (1, [0]),
        ]:
            with self.assertRaises(ValueError):
                forks.validate(t, json.dumps(dict(pick=k, turns=points)))

    def test_review_must_locate_the_change(self):
        marks = {"zz.0": dict(matched=True, turns=[1, 2]), "zz.1": dict(matched=True, turns=[2])}
        self.assertTrue(forks.agreed(marks, "zz", 1))
        self.assertFalse(forks.agreed(marks, "zz", 0))
        self.assertFalse(forks.agreed(marks, "yy", 1))
        marks["zz.1"]["matched"] = False
        self.assertFalse(forks.agreed(marks, "zz", 1))

    def test_opposite_answer_order_in_cross_check(self):
        pair = forks.shared(self.t, json.dumps(material()))
        for uid in map(str, range(12)):
            task = forks.cross(uid, 5, "route", 8, pair)
            example = json.loads(task.messages[1]["content"])
            actual = example["endings"].index(pair[0][-1]["a"]) + 1

            def review(k, reason):
                return forks.consistent(task, json.dumps(dict(pick=k, reason=reason)))["matched"]

            self.assertTrue(review(actual, "ok"))
            self.assertFalse(review(3 - actual, "ok"))
            self.assertFalse(review(0, "事实"))
            with self.assertRaises(ValueError):
                review(actual, "生硬")

    def test_common_history_and_split(self):
        from collections import Counter

        from natlife.fork_archive import assert_fork, key, no_overlap, select

        pair = forks.shared(self.t, json.dumps(material()))
        self.assertEqual(assert_fork(pair, "3.1"), 1)
        pair[1][0]["a"] = "不可更改的前文"
        with self.assertRaises(ValueError):
            assert_fork(pair, "3.1")
        data = [
            dict(
                source="studio2",
                family="focus",
                dialogues=[[dict(u=f"事件{i}"), dict(u=f"问题{i // 2}")]],
            )
            for i in range(20)
        ]
        blocked = {key("事件0")}
        selected = select(data, blocked, Counter())
        self.assertEqual(len(selected), 19)
        no_overlap(selected, blocked)
        same = [r for r in selected if r["dialogues"][0][-1]["u"] == "问题3"]
        self.assertEqual(same[0]["part"], same[1]["part"])
        same[0]["part"] = "train" if same[0]["part"] == "dev" else "dev"
        with self.assertRaises(ValueError):
            no_overlap(selected, blocked)

    def test_collection_parser(self):
        def response(obj):
            return SimpleNamespace(
                status_code=200,
                json=lambda: dict(
                    usage={}, choices=[dict(finish_reason="stop", message=dict(content=json.dumps(obj)))]
                ),
            )

        t = SimpleNamespace(level="3.1", version="fork2", messages=(), cap=50)
        auth = ("https://example.invalid", "placeholder", "stub")
        with patch.object(collect.requests, "post", return_value=response(material())):
            status, _, data = collect.query(auth, t)
        self.assertEqual(status, "ok")
        check = forks.blind("f9", 3, "task", 3, data, 0)
        with patch.object(collect.requests, "post", return_value=response(dict(pick=0, turns=[]))):
            status, _, data = collect.query(auth, check)
        self.assertEqual((status, data["matched"]), ("ok", False))
