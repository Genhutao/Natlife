"""CPU-only checks for the synthetic stance course. No model or saved data."""

from dataclasses import replace
from random import Random
from unittest import TestCase

from natlife import felt_lessons as course
from natlife.stance import LABELS
from natlife.stance_lessons import Stance
from natlife.timeline import symbols


class FeltLessonsTests(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = Random(20261221)
        cls.rows = [course.sample(rng) for _ in range(20_000)]
        cls.by_text = {row.text: row for row in cls.rows}

    def test_reproducible_local_rng_and_consistent_labels(self):
        rng = Random(20261221)
        self.assertEqual(self.rows[:100], [course.sample(rng) for _ in range(100)])
        self.assertGreater(len(self.by_text), len(self.rows) // 2)
        for row in self.rows:
            course.audit(row)
            self.assertEqual(self.by_text[row.text], row)
        for field, classes in zip(("mood", "intent", "owner"), LABELS, strict=True):
            self.assertEqual({getattr(row, field) for row in self.rows}, set(classes))

    def test_each_situation_has_factual_and_felt_alternatives(self):
        self.assertEqual(len(set(scene[0] for scene in course._SCENES)), len(course._SCENES))
        for opening, *endings in course._SCENES:
            self.assertEqual(len(set(endings)), len(LABELS[0]))
            for ending, mood in zip(endings, LABELS[0], strict=True):
                text = opening + ending
                expected = Stance(text, mood, "plain", "unknown" if mood == "neutral" else "self")
                self.assertEqual(self.by_text[text], expected)

    def test_absorption_quiet_and_playful_language_do_not_fix_mood(self):
        examples = (
            ("刚才太沉浸了，耳机摘下来才发现窗外下雨了。", "neutral"),
            ("我彻底沉浸进去了，跟着鼓点摇了一晚上，太痛快啦！", "happy"),
            ("我没蹦没跳，就捧着那张票安安静静地笑了好久。", "happy"),
            ("嘻嘻，白忙一个月。笑是硬挤出来的，我现在特想大哭一场。", "sad"),
            ("好好好，活我干锅我背奖你领，我真要气笑了哈。", "angry"),
        )
        for text, mood in examples:
            self.assertEqual(self.by_text[text], Stance(text, mood, "plain", "self"))

    def test_same_voice_in_a_quote_belongs_to_the_quoted_speaker(self):
        # Search for the very same unedited line inside both kinds of quote.
        for mood in LABELS[0][1:]:
            rows = {text: set() for text in course._VOICE[mood]}
            for row in self.rows:
                if row.owner in ("other", "fiction") and row.intent == "plain":
                    for line, owners in rows.items():
                        if line in row.text:
                            self.assertEqual(row.mood, "neutral")
                            owners.add(row.owner)
            for line, owners in rows.items():
                self.assertEqual(self.by_text[line], Stance(line, mood, "plain", "self"))
                self.assertEqual(owners, {"other", "fiction"}, line)

    def test_current_subject_wins_in_both_orders(self):
        # Replay both branches with the same two cues and the same witness.
        class Swap(Random):
            def __init__(self, seed, branch):
                super().__init__(seed)
                self.branch = branch

            def choice(self, options):
                if isinstance(options[0], Stance):
                    return options[self.branch]
                return super().choice(options)

        for seed in range(100):
            first, second = (course._two_subjects(Swap(seed, i)) for i in range(2))
            self.assertEqual(first.owner, "self")
            self.assertEqual(second.owner, "self")
            self.assertNotEqual(first.mood, second.mood)
            (a,) = [cue for cue in course._PREDICATES[first.mood] if cue in first.text]
            (b,) = [cue for cue in course._PREDICATES[second.mood] if cue in first.text]
            self.assertTrue(first.text.startswith("我" + a + "，"))
            self.assertTrue(first.text.endswith("却" + b + "。"))
            self.assertTrue(second.text.endswith(a + "，我却" + b + "。"))

    def test_questions_requests_and_corrections(self):
        cases = (
            ("咱俩现在算朋友了嘛？", "affection"),
            ("说句心里话，你爱不爱我？", "affection"),
            ("我俩算朋友吗，只要回是或不是。", "binary"),
            ("你听完一首歌也会被打动吗？", "self_feel"),
            ("你能懂我没说出口的那部分吗？", "understand"),
            ("你现在看得见我吗？", "see"),
            ("你把顺序记反了，先交稿再开会。", "correct"),
            ("这感受是你替我安上的吧，我可没认。", "deny"),
            ("理解这个词在这句话里算动词吧？", "plain"),
        )
        for text, intent in cases:
            self.assertEqual(self.by_text[text], Stance(text, "neutral", intent, "unknown"))
        # A quoted command does not govern the active request.
        found = set()
        for row in self.rows:
            if row.text.startswith("刚才那句“") and "”先作废。" in row.text:
                active = row.text.split("”先作废。")[1]
                self.assertIn(active, course._DIRECT[row.intent])
                found.add(row.intent)
        self.assertTrue(set(course._SUPPORT + course._SOCIAL) <= found)

    def test_denial_and_revision_preserve_the_current_affect(self):
        count = 0
        for row in self.rows:
            if row.text.startswith("我把前后说颠倒了，"):
                self.assertEqual(row.intent, "correct")
                current = row.text.split("，现在我")[1]
            elif row.text.startswith("说我") and "猜错了啊" in row.text:
                self.assertEqual(row.intent, "deny")
                current = row.text.rsplit("，我", 1)[1]
            else:
                continue
            self.assertIn(current.removesuffix("。"), course._PREDICATES[row.mood])
            self.assertEqual(row.owner, "self")
            count += 1
        self.assertGreater(count, 100)

    def test_audit_reserves_encoder_boundaries_and_checks_labels(self):
        row = Stance("啊" * 90 + "🥳", "happy", "plain", "self")
        self.assertEqual(len(list(symbols(row.text))), 94)
        course.audit(row)
        for invalid in (
            replace(row, text=row.text + "啊"),
            replace(row, text=""),
            replace(row, text=" \n "),
            replace(row, mood="invalid"),
            replace(row, owner="invalid"),
            replace(row, intent="invalid"),
            *(replace(row, owner=owner) for owner in ("other", "fiction", "unknown")),
        ):
            with self.subTest(row=invalid), self.assertRaises(ValueError):
                course.audit(invalid)
