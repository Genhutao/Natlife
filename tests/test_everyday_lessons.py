"""Check the facts recoverable from the text alone, including answer order."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import cache
from random import Random
import re
import unittest

from natlife import everyday_lessons as course


@cache
def _patterns(topic):
    # Compile just the published surface forms. There is no access to the draw,
    # source annotations, interleaving order, or the generator's internal state.
    vocab = {"p": topic.subjects, "a": topic.a.values, "b": topic.b.values}
    fields = {k: f"(?P<{k}>{'|'.join(map(re.escape, bank))})" for k, bank in vocab.items()}

    def forms(*entries):
        return [
            (re.compile(form.format(**fields)), kind)
            for patterns, kind in entries
            for form in patterns.split("|")
        ]

    tell = forms((topic.a.tell, "a"), (topic.b.tell, "b"), (topic.together, "ab"), (topic.update, "update"))
    ask = forms(
        (topic.a.ask, ("a",)), (topic.b.ask, ("b",)), (topic.earlier, ("old",)),
        (topic.reverse, ("p",)), (topic.pair[0], ("a", "b")), (topic.pair[1], ("b", "a")),
        (topic.history[0], ("old", "b")), (topic.history[1], ("b", "old")),
        ("|".join(course._FOLLOW), ("follow",)),
    )
    return tell, ask


def _read(patterns, text, prefixes):
    for prefix in prefixes:
        if text.startswith(prefix):
            for pattern, kind in patterns:
                match = pattern.fullmatch(text, len(prefix))
                if match:
                    return match, kind
    raise AssertionError(f"unrecognized clause {text!r}")


def _replay(row):
    """Replay all statements in order and answer the final question independently."""
    topic, mode = course._FAMILIES[row.family]
    tells, asks = _patterns(topic)
    messages = row.turns
    question = row.question.removesuffix("？")
    prefixes = ("", "对了，", "那", "问下，")
    if mode in ("follow", "contrast"):
        prior, keys = _read(asks, messages[-1].removesuffix("？"), prefixes)
        messages = messages[:-1]
        if mode == "follow":
            target, special = _read(asks, question, prefixes)
            assert special == ("follow",) and target["p"] != prior["p"]
        else:
            target = prior
            if question in course._NOW:
                assert keys == ("old",)
                keys = ("b",)
            else:
                assert question in course._BEFORE and keys == ("b",)
                keys = ("old",)
    else:
        target, keys = _read(asks, question, prefixes)

    facts = defaultdict(list)
    last = None
    for t, line in enumerate(messages):
        if line in course._ASIDES:
            last = None
            continue
        corrected = line.startswith(course._CORRECT)
        if line in course._WITHDRAW or corrected:
            assert last is not None and len(facts[last]) == 1
            facts[last].pop()
            if not corrected:
                last = None
                continue
        match, kind = _read(tells, line.rstrip("。！"), course._LEADS + course._CORRECT)
        if corrected:
            assert last == (match["p"], kind)
        last = (match["p"], kind) if kind in ("a", "b") else None
        for field in ("b" if kind == "update" else kind):
            series = facts[match["p"], field]
            assert len(series) == int(kind == "update")
            series.append((match[field], (t, *match.span(field)), (t, *match.span("p"))))

    if mode == "follow":
        assert facts[prior["p"], keys[0]], "the earlier user question needs its own evidence"
    if keys == ("p",):
        results = [
            (p, series[-1][2]) for (p, field), series in facts.items()
            if field == "b" and series and series[-1][0] == target["b"]
        ]
        assert len(results) <= 1
        if results:
            person, span = results[0]
            return (span,), {"我": "peer", "你": "self"}.get(person, "copy")
        return (), "missing"
    result = []
    for key in keys:
        series = facts[target["p"], "b" if key == "old" else key]
        if not series:
            assert len(keys) == 1
            return (), "missing"
        if key == "old" or mode == "contrast":
            assert len(series) == 2
        result.append(series[0 if key == "old" else -1][1])
    return tuple(result), "copy"


class EverydayLessonsTest(unittest.TestCase):
    def test_same_seed_same_user_messages(self):
        first, second = Random(9734), Random(9734)
        for _ in range(128):
            self.assertEqual(course.sample(first), course.sample(second))

    def test_replay_and_coverage(self):
        rng = Random(753231)
        families, answers, labels, lengths = (Counter() for _ in range(4))
        for _ in range(5000):
            row = course.sample(rng)
            course.audit(row)
            self.assertEqual(_replay(row), (row.answers, row.answer_as), row)
            families[row.family] += 1
            answers[len(row.answers)] += 1
            labels[row.answer_as] += 1
            lengths[len(row.turns)] += 1
        self.assertGreaterEqual(len(course._TOPICS), 10)
        self.assertEqual(set(families), set(course._FAMILIES))
        self.assertEqual(set(labels), {"copy", "peer", "self", "missing"})
        self.assertEqual(set(answers), {0, 1, 2})
        self.assertEqual(set(lengths), set(range(2, 10)))

    def test_audit_rejects_broken_supervision(self):
        rng = Random(219)
        rows = [course.sample(rng) for _ in range(200)]
        pair = next(row for row in rows if len(row.answers) == 2)
        peer = next(row for row in rows if row.answer_as == "peer")
        for malformed in (
            replace(pair, answers=pair.answers[:1]),
            replace(pair, answers=pair.answers[:1] * 2),
            replace(peer, answer_as="copy"),
            replace(peer, answer_as="self"),
            replace(peer, answer_as="missing"),
            replace(peer, answers=((-1, 0, 1),)),
            replace(peer, question="🙂" * 17),
            replace(peer, turns=peer.turns * 5),
            replace(peer, family="unknown"),
        ):
            with self.assertRaises(ValueError):
                course.audit(malformed)

    def test_pair_order_follows_question_even_when_the_vocabulary_overlaps(self):
        rng = Random(5481)
        checked = set()
        for _ in range(1500):
            row = course.sample(rng)
            if len(row.answers) != 2:
                continue
            checked.add(row.family)
            course.audit(row)
            with self.assertRaises(ValueError):
                course.audit(replace(row, answers=row.answers[::-1]))
        self.assertIn("everyday_monthly_pair", checked)
        self.assertIn("everyday_home_pair", checked)
        self.assertIn("everyday_trip_history", checked)


if __name__ == "__main__":
    unittest.main()
