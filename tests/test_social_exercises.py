"""Invariants for the two voices, quoted speech and social follow-ups."""

import unittest
from random import Random

from natlife import social_exercises as sx
from natlife.fact_exercises import Exercise


def _draw(family, heldout, seed, missing=False):
    return family(sx._Dialog(Random(seed), heldout, missing, family.__name__))


def _spans(scene):
    return tuple(scene.turns[i][start:end] for i, start, end in scene.answers)


def _main_lines(scene, heldout):
    return [line for line in scene.turns if line not in sx._ASIDE[heldout]]


def _matches(text, bank, heldout):
    return [v for v in bank[heldout] if v in text]


class SocialExercises(unittest.TestCase):
    def test_stream_shape_tone_and_split(self):
        questions, answers = [], []
        for heldout in (False, True):
            rng = Random(121)
            stream = [sx.sample(rng, heldout) for _ in range(4800)]
            again = Random(121)
            self.assertEqual(stream[:30], [sx.sample(again, heldout) for _ in range(30)])
            self.assertGreaterEqual(len({e.family for e in stream}), 20)
            self.assertEqual({len(e.turns) for e in stream}, set(range(2, 7)))
            self.assertEqual({len(e.answers) for e in stream}, {0, 1, 2})
            missing = sum(not e.answers for e in stream) / len(stream)
            self.assertTrue(0.12 <= missing <= 0.18, missing)
            no_mark = sum(not e.question.endswith("？") for e in stream) / len(stream)
            self.assertTrue(0.25 < no_mark < 0.55, no_mark)
            # A bare training follow-up can be "小郝呢". The held-out version
            # uses a separate phrase such as "轮到叶非呢".
            self.assertEqual(min(len(e.question) for e in stream), 5 if heldout else 3)
            self.assertTrue(any(len(e.question) >= 20 for e in stream))
            self.assertGreater(sum("？" in "".join(e.turns) for e in stream), len(stream) // 4)
            for scene in stream:
                self.assertIsInstance(scene, Exercise)
                self.assertIsInstance(scene.turns, tuple)
                self.assertIsInstance(scene.answers, tuple)
                self.assertTrue(all(0 < len(t) <= 35 for t in (*scene.turns, scene.question)), scene)
                self.assertFalse(set("{}|") & set(scene.question + "".join(scene.turns)), scene)
                for i, start, end in scene.answers:
                    self.assertTrue(0 <= i < len(scene.turns), scene)
                    self.assertTrue(0 <= start < end <= len(scene.turns[i]), scene)
                    value = scene.turns[i][start:end]
                    self.assertLessEqual(len(value), 12)
                    self.assertNotIn(value, scene.question)
                    self.assertEqual(sum(t.count(value) for t in scene.turns), 1, scene)
            questions.append({e.question for e in stream})
            answers.append({v for e in stream for v in _spans(e)})
        self.assertFalse(questions[0] & questions[1])
        self.assertFalse(answers[0] & answers[1])

    def test_removed_facts(self):
        for heldout in (False, True):
            for family in sx._FAMILIES:
                for seed in range(40):
                    full = _draw(family, heldout, seed)
                    hidden = _draw(family, heldout, seed, missing=True)
                    self.assertTrue(full.answers)
                    self.assertEqual(hidden.answers, ())
                    self.assertEqual(full.question, hidden.question)
                    self.assertEqual(len(full.turns), len(hidden.turns))
                    changed = {i for i, text in enumerate(full.turns) if hidden.turns[i] != text}
                    self.assertEqual(changed, {i for i, _, _ in full.answers}, full)
                    for value in _spans(full):
                        self.assertFalse(any(value in line for line in hidden.turns), (value, hidden))

    def test_contrastive_followups_keep_the_same_facts(self):
        for first, second in (
            (sx._my_role, sx._your_role),
            (sx._accepted, sx._declined),
            (sx._quoted_i, sx._quoted_you),
        ):
            for heldout in (False, True):
                for seed in range(64):
                    a = _draw(first, heldout, seed)
                    b = _draw(second, heldout, seed)
                    self.assertCountEqual(_main_lines(a, heldout), _main_lines(b, heldout))
                    self.assertNotEqual(_spans(a), _spans(b))
                    left = a.turns[a.answers[0][0]]
                    right = b.turns[b.answers[0][0]]
                    if first is sx._my_role:
                        self.assertIn("我", left)
                        self.assertIn("你", right)
                    elif first is sx._accepted:
                        self.assertIn("算我一个", left)
                        self.assertIn("我就不去了", right)
                    else:
                        self.assertEqual(left, right)
                        speaker, listener = _spans(a)[0], _spans(b)[0]
                        if "收到" in left or "听见" in left:
                            self.assertLess(left.index(listener), left.index(speaker))
                        else:
                            self.assertLess(left.index(speaker), left.index(listener))

    def test_appointment_update(self):
        for heldout in (False, True):
            for family, which in ((sx._meeting_initial, 0), (sx._meeting_moved, -1)):
                for seed in range(60):
                    scene = _draw(family, heldout, seed)
                    (name,) = _matches(scene.question, sx._PERSON, heldout)
                    locations = [
                        place
                        for line in scene.turns
                        if name in line
                        for place in _matches(line, sx._PLACE, heldout)
                    ]
                    self.assertEqual(len(locations), 2, scene)
                    self.assertEqual(_spans(scene), (locations[which],), scene)

    def test_namesakes_and_elliptical_questions(self):
        for heldout in (False, True):
            for seed in range(60):
                a = _draw(sx._same_name, heldout, seed)
                (group,) = _matches(a.question, sx._GROUP, heldout)
                (person,) = _matches(a.question, sx._NEUTRAL, heldout)
                (valid,) = [line for line in a.turns if group in line]
                self.assertNotIn(person, valid)
                self.assertEqual(_spans(a), tuple(_matches(valid, sx._GIFT, heldout)))
                b = _draw(sx._ellipsis, heldout, seed)
                (name,) = _matches(b.question, sx._PERSON, heldout)
                evidence = b.turns[b.answers[0][0]]
                self.assertIn(name, evidence)
                self.assertNotIn(name, b.turns[-1])
                self.assertEqual(_spans(b), tuple(_matches(evidence, sx._CAST, heldout)))

    def test_swapping_tasks_requires_the_other_persons_original_turn(self):
        for heldout in (False, True):
            seen = set()
            for seed in range(100):
                scene = _draw(sx._swap, heldout, seed)
                # Only the question body determines who is being asked about.
                body = scene.question.rsplit("，", 1)[-1]
                owner = "你" if "你" in body else "我"
                seen.add(owner)
                source = scene.turns[scene.answers[0][0]]
                self.assertIn("我" if owner == "你" else "你", source)
                self.assertNotIn(owner, source)
                self.assertEqual(_spans(scene), tuple(_matches(source, sx._JOB, heldout)))
            self.assertEqual(seen, {"我", "你"})

    def test_two_answers_can_reverse_the_order_of_the_evidence(self):
        for heldout in (False, True):
            seen = set()
            for seed in range(100):
                scene = _draw(sx._meeting_pair, heldout, seed)
                (name,) = _matches(scene.question, sx._PERSON, heldout)
                self.assertEqual(len(scene.answers), 2)
                first, last = [n for n, _, _ in scene.answers]
                self.assertNotEqual(first, last)
                self.assertTrue(all(name in scene.turns[i] for i in (first, last)))
                values = _spans(scene)
                time_first = values[0] in sx._TIME[heldout]
                seen.add((time_first, first > last))
                self.assertIn(values[int(time_first)], sx._PLACE[heldout])
                self.assertIn(values[int(not time_first)], sx._TIME[heldout])
                first_word = min(
                    (scene.question.index(word), word)
                    for word in ("在哪", "去哪", "地点", "地方", "时间", "什么时候", "几时")
                    if word in scene.question
                )[1]
                self.assertEqual(time_first, first_word in ("时间", "什么时候", "几时"), scene)
            self.assertEqual(len(seen), 4)


if __name__ == "__main__":
    unittest.main()
