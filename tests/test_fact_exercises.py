"""Check dialogue invariants independently of any tokenizer or model."""

import unittest
from random import Random

from natlife import fact_exercises as fx


def _values(exercise):
    return tuple(exercise.turns[i][a:b] for i, a, b in exercise.answers)


def _scenes(generator, heldout=False, count=64):
    for seed in range(count):
        yield generator(fx._Scene(Random(seed), heldout, False, generator.__name__[1:]))


def _in_order(text, words):
    return sorted((word for word in words if word in text), key=text.index)


class FactExerciseTests(unittest.TestCase):
    def test_public_stream(self):
        questions, phrases = [], []
        for heldout in (False, True):
            rng = Random(8833)
            draws = [fx.sample(rng, heldout) for _ in range(5000)]
            again = Random(8833)
            self.assertEqual(draws[:20], [fx.sample(again, heldout) for _ in range(20)])
            self.assertGreaterEqual(len({e.family for e in draws}), 20)
            self.assertEqual({len(e.turns) for e in draws}, set(range(2, 7)))
            self.assertEqual({len(e.answers) for e in draws}, {0, 1, 2})
            missing = sum(not e.answers for e in draws) / len(draws)
            self.assertTrue(0.12 <= missing <= 0.18, missing)
            lengths = [len(t) for e in draws for t in e.turns]
            self.assertTrue(14 <= sum(lengths) / len(lengths) <= 18)
            self.assertTrue(0 < min(lengths) <= max(lengths) <= 35)
            for e in draws:
                self.assertIsInstance(e, fx.Exercise)
                self.assertIsInstance(e.turns, tuple)
                self.assertIsInstance(e.answers, tuple)
                self.assertTrue(0 < len(e.question) <= 35, e)
                self.assertFalse(any(set("{}|") & set(t) for t in (*e.turns, e.question)), e)
                for i, start, end in e.answers:
                    self.assertTrue(0 <= i < len(e.turns), e)
                    self.assertTrue(0 <= start < end <= len(e.turns[i]), e)
                    value = e.turns[i][start:end]
                    self.assertLessEqual(len(value), 12)
                    self.assertNotIn(value, e.question, e)
                    self.assertEqual(sum(t.count(value) for t in e.turns), 1, e)
            questions.append({e.question for e in draws})
            phrases.append({value for e in draws for value in _values(e)})
        self.assertFalse(questions[0] & questions[1])
        self.assertFalse(phrases[0] & phrases[1])

    def test_omission_changes_only_evidence_and_keeps_question(self):
        for heldout in (False, True):
            for generator in fx._FAMILIES:
                for seed, full in enumerate(_scenes(generator, heldout, 40)):
                    missing = generator(fx._Scene(Random(seed), heldout, True, full.family))
                    self.assertTrue(full.answers)
                    self.assertEqual(missing.answers, ())
                    self.assertEqual(full.question, missing.question)
                    self.assertEqual(len(full.turns), len(missing.turns))
                    changed = {i for i, t in enumerate(full.turns) if t != missing.turns[i]}
                    self.assertEqual(changed, {i for i, _, _ in full.answers}, full)
                    for value in _values(full):
                        self.assertFalse(any(value in t for t in missing.turns), (value, missing))

    def test_two_people_follow_the_requested_order(self):
        for heldout in (False, True):
            for generator, cues in ((fx._drinks, fx._NAME), (fx._organizers, fx._DUTY)):
                reversed_order = set()
                for e in _scenes(generator, heldout):
                    keys = _in_order(e.question, cues[heldout])
                    self.assertEqual(len(keys), 2, e)
                    self.assertEqual(len(e.answers), 2)
                    for key, (i, _, _) in zip(keys, e.answers):
                        self.assertIn(key, e.turns[i], e)
                    if generator is fx._organizers:
                        line = e.turns[e.answers[0][0]]
                        order = _in_order(line, fx._NAME[heldout])
                        expected = dict(zip(sorted(keys, key=line.index), order))
                        self.assertEqual(_values(e), tuple(expected[k] for k in keys), e)
                    reversed_order.add(e.answers[0] > e.answers[1])
                self.assertEqual(reversed_order, {True, False})

    def test_old_and_latest_locations(self):
        for heldout in (False, True):
            for generator, position in ((fx._was_at, 0), (fx._moved, -1)):
                for e in _scenes(generator, heldout):
                    (item,) = _in_order(e.question, fx._THING[heldout])
                    spots = [v for t in e.turns if item in t for v in _in_order(t, fx._SPOT[heldout])]
                    self.assertGreaterEqual(len(spots), 2)
                    self.assertEqual(_values(e), (spots[position],), e)

    def test_negation_changes_the_answer_for_the_same_history(self):
        for heldout in (False, True):
            liked = _scenes(fx._preference, heldout)
            disliked = _scenes(fx._dislike, heldout)
            for yes, no in zip(liked, disliked):
                self.assertEqual(yes.turns, no.turns)
                self.assertNotEqual(_values(yes), _values(no))
                i = yes.answers[0][0]
                self.assertEqual(i, no.answers[0][0])
                good, bad = _values(yes)[0], _values(no)[0]
                self.assertIn(good, yes.turns[i])
                self.assertIn(bad, yes.turns[i])
                self.assertTrue(
                    any(
                        phrase in yes.turns[i]
                        for phrase in (
                            "最爱喝" + good,
                            "最喜欢" + good,
                            "最爱的是" + good,
                            "最喜欢喝" + good,
                        )
                    ),
                    yes,
                )
                self.assertTrue(
                    any(
                        phrase in no.turns[i]
                        for phrase in (
                            "不喜欢" + bad,
                            "不爱" + bad,
                            "不爱喝" + bad,
                            bad + "喝不惯",
                        )
                    ),
                    no,
                )

    def test_neighboring_stops(self):
        for heldout in (False, True):
            for generator, step in ((fx._previous_stop, -1), (fx._next_stop, 1)):
                for e in _scenes(generator, heldout):
                    (stop,) = _in_order(e.question, fx._PLACE[heldout])
                    places = [p for t in e.turns for p in _in_order(t, fx._PLACE[heldout])]
                    route = list(dict.fromkeys(places))
                    self.assertEqual(len(route), 4, e)
                    self.assertEqual(_values(e), (route[route.index(stop) + step],), e)

    def test_follow_a_clue_across_turns(self):
        for heldout in (False, True):
            for generator, cues, bridges, values in (
                (fx._indirect_location, fx._NAME, fx._THING, fx._SPOT),
                (fx._indirect_owner, fx._PATTERN, fx._COLOR, fx._NAME),
            ):
                for e in _scenes(generator, heldout):
                    (key,) = _in_order(e.question, cues[heldout])
                    (first,) = [t for t in e.turns if key in t]
                    (bridge,) = _in_order(first, bridges[heldout])
                    (second,) = [t for t in e.turns if bridge in t and t != first]
                    (expected,) = _in_order(second, values[heldout])
                    self.assertEqual(_values(e), (expected,), e)


if __name__ == "__main__":
    unittest.main()
