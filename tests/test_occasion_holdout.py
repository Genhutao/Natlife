"""只检查盲测自身的格式、证据引用与成对约束。"""

from collections import defaultdict
from pathlib import Path
from runpy import run_path
import unittest


# 直接载入本题集，避免初始化应用、加载训练数据或调用模型。
cases = run_path(str(Path(__file__).absolute().parents[1] / "natlife" / "occasion_holdout.py"))["cases"]

FIELDS = {"person", "place", "food", "activity", "feeling", "weather", "day", "period"}
PERIODS = {"早上", "中午", "下午", "晚上", "深夜"}
WEATHER = {"下雨", "下雪", "晴天", "刮风", "阴天", "起雾", "很热", "很冷"}


class TestOccasionHoldout(unittest.TestCase):
    def test_reproducible_independent_calls(self):
        previous = cases()
        self.assertEqual(previous, cases(924717))
        self.assertEqual(cases(17), cases(17))
        self.assertEqual({r["id"] for r in previous}, {r["id"] for r in cases(17)})
        previous[0].clear()
        self.assertEqual(cases(), cases(924717))
        self.assertTrue(cases()[0])

    def test_records_and_timeline(self):
        for seed in (924717, 0, 17):
            rows = cases(seed)
            self.assertIsInstance(rows, tuple)
            self.assertGreaterEqual(len(rows), 32)
            self.assertEqual(len(rows), len({row["id"] for row in rows}))
            for row in rows:
                with self.subTest(seed=seed, case=row["id"]):
                    self.assertEqual(set(row), {"id", "family", "events", "questions", "expect"})
                    for name in ("id", "family"):
                        self.assertIsInstance(row[name], str)
                        self.assertTrue(row[name].strip())
                    for name in ("events", "questions", "expect"):
                        self.assertIsInstance(row[name], tuple)
                    self.assertTrue(3 <= len(row["events"]) <= 8)
                    self.assertTrue(row["questions"])
                    self.assertEqual(len(row["expect"]), len(row["questions"]))
                    timeline = []
                    for entry in row["events"] + row["questions"]:
                        self.assertIsInstance(entry, tuple)
                        self.assertEqual(len(entry), 2)
                        day, text = entry
                        self.assertIs(type(day), int)
                        self.assertGreaterEqual(day, 40)
                        self.assertIsInstance(text, str)
                        self.assertTrue(text.strip())
                        timeline.append(day)
                    self.assertEqual(timeline, sorted(timeline))
                    self.assertLessEqual(timeline[-1] - timeline[0] + 1, 5)

    def test_labels_and_evidence(self):
        for seed in (924717, 17):
            for row in cases(seed):
                with self.subTest(seed=seed, case=row["id"]):
                    history = row["events"]
                    for turn, expected in zip(row["questions"], row["expect"]):
                        self.assertIsInstance(expected, tuple)
                        self.assertEqual(len(expected), 4)
                        status, field, value, sources = expected
                        self.assertIn(status, {"answer", "missing", "ambiguous"})
                        self.assertIn(field, FIELDS)
                        self.assertIsInstance(value, str)
                        self.assertIsInstance(sources, tuple)
                        if status != "answer":
                            self.assertEqual((value, sources), ("", ()))
                            continue
                        self.assertTrue(value.strip())
                        self.assertEqual(value, value.strip())
                        self.assertTrue(sources)
                        self.assertEqual(sources, tuple(sorted(set(sources))))
                        for index in sources:
                            self.assertIs(type(index), int)
                            self.assertTrue(1 <= index <= len(history))
                            self.assertLessEqual(history[index - 1][0], turn[0])
                        if field == "day":
                            self.assertRegex(value, r"^[0-9]+$")
                            self.assertTrue(40 <= int(value) <= turn[0])
                            self.assertLess(turn[0] - int(value), 5)
                        elif field == "weather":
                            self.assertIn(value, WEATHER)
                        elif field == "period":
                            self.assertIn(value, PERIODS)
                        else:
                            self.assertTrue(any(value in history[i - 1][1] for i in sources))

    def test_only_one_event_changes_in_a_pair(self):
        families = defaultdict(list)
        for row in cases():
            families[row["family"]].append(row)
        pairs = 0
        for family, group in families.items():
            if len(group) == 1:
                continue
            with self.subTest(family=family):
                self.assertEqual(len(group), 2)
                pairs += 1
                left, right = group
                self.assertEqual(left["questions"], right["questions"])
                self.assertEqual(left["expect"][:-1], right["expect"][:-1])
                self.assertEqual(len(left["events"]), len(right["events"]))
                changed = []
                for index, (a, b) in enumerate(zip(left["events"], right["events"]), 1):
                    self.assertEqual(a[0], b[0])
                    if a[1] != b[1]:
                        changed.append(index)
                self.assertEqual(len(changed), 1)
                a, b = left["expect"][-1], right["expect"][-1]
                self.assertEqual(a[0], "answer")
                self.assertEqual(a[:2], b[:2])
                self.assertNotEqual(a[2], b[2])
                self.assertIn(changed[0], a[3])
                self.assertIn(changed[0], b[3])
        self.assertGreaterEqual(pairs, 10)

    def test_coverage_and_clarifications(self):
        rows = cases()
        labels = [item for row in rows for item in row["expect"]]
        for status in ("answer", "missing"):
            self.assertEqual({item[1] for item in labels if item[0] == status}, FIELDS)
        self.assertTrue(any(row["expect"][-1][0] == "ambiguous" for row in rows))
        self.assertTrue(any(len(item[3]) > 1 for item in labels))
        followups = [row for row in rows if len(row["questions"]) > 1]
        self.assertGreaterEqual(len({row["family"] for row in followups}), 10)
        for row in followups:
            for previous in row["expect"][:-1]:
                self.assertEqual(previous[0], "ambiguous")
                self.assertEqual(previous[1], row["expect"][-1][1])


if __name__ == "__main__":
    unittest.main()
