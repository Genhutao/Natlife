"""Read the Chinese turns back independently of the generated labels."""

import json
import re
import unittest
from collections import Counter
from dataclasses import asdict, replace
from functools import cache
from random import Random
from string import Formatter

from natlife import exchange_lessons as e
from natlife.participant_lessons import Participant
from natlife.timeline import symbols


def _options(values):
    return "(?:" + "|".join(map(re.escape, values)) + ")"


@cache
def _patterns(verb, slot):
    vocabulary = {
        "s": _options(e._PEOPLE),
        "r": _options(e._PEOPLE),
        "o": _options(obj[1:] for obj in e._THINGS[verb]),
        "c": _options(dict.fromkeys(obj[0] for obj in e._THINGS[verb])),
        "v": verb,
    }

    def compile_form(form, leads, endings, optional=False):
        parts = [_options(leads)]
        for literal, field, _, _ in Formatter().parse(form):
            parts.append(re.escape(literal))
            if field:
                parts.append(f"(?P<{field}>{vocabulary[field]})")
                if optional and field == "s":
                    parts.append("?")
        return re.compile("".join(parts) + _options(endings))

    statements = [
        compile_form(form, (*e._LEADS, *e._REVISE, "刚才"), e._ENDS, form in e._forms(verb, True))
        for form in e._forms(verb, False)
    ]
    queries = e._ASK[slot] + (e._ASK_OTHER[verb][slot],)
    if verb == "送":
        queries += e._ASK_GIFT[slot]
    return statements, [compile_form(form, e._OPEN, e._CLOSE) for form in queries]


def _parse(patterns, text, verb):
    for pattern in patterns:
        match = pattern.fullmatch(text)
        if match:
            if "c" in match.groupdict() and match["c"] + match["o"] not in e._THINGS[verb]:
                raise AssertionError(f"wrong classifier in {text!r}")
            return match
    raise AssertionError(f"cannot read {text!r}")


def _replay(row):
    # Read the anchors in the question, update active facts in chronological
    # order, then find the sole answer. No training labels are used here.
    _, domain, role = row.family.split("_")
    verb = next(v for v, name in e._DOMAINS.items() if name == domain)
    slot = ("sender", "receiver", "item").index(role)
    statements, queries = _patterns(verb, slot)
    query = _parse(queries, row.question, verb)
    anchors = {i: query[key] for i, key in enumerate("sro") if i != slot}
    if "sro"[slot] in query.groupdict():
        raise AssertionError("question contains its own answer field")
    previous = set()
    active = []
    for t, text in enumerate(row.turns):
        if text in e._CHAT:
            continue
        match = _parse(statements, text, verb)
        fact = (match["s"] or "我", match["r"], match["o"])
        if fact[0] == fact[1] or fact in previous:
            raise AssertionError("self-transfer or repeated assertion")
        if not match["s"] and (active or "我" in text):
            raise AssertionError("unclear omitted speaker")
        previous.add(fact)
        if text.startswith(e._REVISE):
            old, _, _ = active.pop()
            if old[slot] == fact[slot] or any(old[i] != fact[i] for i in anchors):
                raise AssertionError("revision must replace the requested field")
        active.append((fact, t, match))
    hits = [it for it in active if all(it[0][i] == word for i, word in anchors.items())]
    if not hits:
        return "missing", ()
    ((fact, t, match),) = hits
    if slot == 0 and match["s"] is None:
        # The source interval starts at the action or the 给 preposition.
        receiver = re.escape(fact[1])
        move = re.search(f"{verb}给?{receiver}|给{receiver}{verb}", match.string)
        if move is None:
            raise AssertionError("omitted speaker has no exchange cue")
        return "implicit_peer", ((t, *move.span()),)
    kind = {"我": "peer", "你": "self"}.get(fact[slot], "copy")
    return kind, ((t, *match.span("sro"[slot])),)


class ExchangeTest(unittest.TestCase):
    def test_replay_and_coverage(self):
        rng = Random(4219)
        families, labels, lengths = Counter(), Counter(), Counter()
        cues, classifiers, implicit_positions = set(), set(), set()
        revisions = chat = overlap = 0
        for _ in range(6000):
            row = e.sample(rng)
            e.audit(row)
            self.assertEqual(_replay(row), (row.answer_as, row.answers), row)
            families[row.family] += 1
            labels[row.answer_as] += 1
            lengths[len(row.turns)] += 1
            revisions += any(text.startswith(e._REVISE) for text in row.turns)
            chat += any(text in e._CHAT for text in row.turns)
            if row.answers:
                ((t, left, right),) = row.answers
                evidence = row.turns[t][left:right]
                self.assertTrue(1 <= len(list(symbols(evidence))) <= 8)
                if row.answer_as == "implicit_peer":
                    cues.add(evidence[0])
                    implicit_positions.add(t)
                if row.answer_as in ("self", "peer"):
                    overlap += evidence in row.turns[t][:left]
                if row.family.endswith("_item") and left:
                    classifiers.add(row.turns[t][left - 1])
        self.assertEqual(len(families), 27)
        self.assertGreater(min(families.values()), 100)
        self.assertEqual(set(labels), {"peer", "self", "copy", "missing", "implicit_peer"})
        self.assertGreater(min(labels.values()), 500)
        self.assertEqual(set(lengths), set(range(1, 8)))
        self.assertGreater(lengths[1], 1500)
        self.assertGreater(chat, 1300)
        self.assertGreater(revisions, 900)
        self.assertGreater(overlap, 90)
        self.assertEqual(cues, set("送分借递交寄发还带给"))
        self.assertTrue({0, 1, 2, 3} <= implicit_positions)
        self.assertGreater(len(classifiers), 30)

    def test_seed_and_json_shape(self):
        left, right = Random(718), Random(718)
        for _ in range(128):
            row = e.sample(left)
            self.assertIsInstance(row, Participant)
            self.assertEqual(row, e.sample(right))
            data = json.loads(json.dumps(asdict(row), ensure_ascii=False))
            self.assertEqual(set(data), {"family", "turns", "question", "answers", "answer_as"})
            self.assertEqual(data["turns"], list(row.turns))
            self.assertEqual(data["answers"], [list(span) for span in row.answers])
            self.assertTrue(all(type(i) is int for span in data["answers"] for i in span))
            self.assertEqual(len(data["answers"]), int(data["answer_as"] != "missing"))
            self.assertTrue(all(isinstance(data[k], str) for k in ("question", "family", "answer_as")))

    def test_viewpoint_and_short_forms(self):
        short = e.sample(Random(13231))
        self.assertEqual(short.turns, ("把这本书送你啦",))
        self.assertEqual((short.answer_as, short.answers), ("implicit_peer", ((0, 4, 6),)))
        for role, text, inquiry, word, kind in (
            ("sender", "我想起来了，我把书送给你了", "谁把书送给你了？", "我", "peer"),
            ("sender", "跟你说，你把书送给我了", "谁送我的书？", "你", "self"),
            ("receiver", "把这本书送你啦", "我把书送谁啦？", "你", "self"),
            ("item", "送你一本书", "我送你啥了？", "书", "copy"),
            ("sender", "给你送了本书", "谁送你的书？", "给你送", "implicit_peer"),
            ("receiver", "小何收到了你送的那本书", "你把书送给谁了？", "小何", "copy"),
        ):
            left = text.rindex(word)
            row = Participant("exchange_gift_" + role, (text,), inquiry, ((0, left, left + len(word)),), kind)
            e.audit(row)
            self.assertEqual(_replay(row), (row.answer_as, row.answers))

    def test_loan_correction_and_reversed_question(self):
        turns = ("你从小满那儿借走了一台相机", "刚才记岔了，我把相机借给你了", "我先喝口水。")
        left = turns[1].index("我")
        corrected = Participant("exchange_loan_sender", turns, "你找谁借了相机？", ((1, left, left + 1),), "peer")
        reversed_loan = Participant("exchange_loan_item", turns[:1], "小满跟你借了啥？", (), "missing")
        for row in (corrected, reversed_loan):
            e.audit(row)
            self.assertEqual(_replay(row), (row.answer_as, row.answers))

    def test_audit_rejects_bad_evidence(self):
        row = Participant("exchange_gift_sender", ("把这本书送你啦",), "谁送你的书？", ((0, 4, 6),), "implicit_peer")
        e.audit(row)
        for change in (
            dict(turns=()),
            dict(turns=row.turns * 2),
            dict(turns=(*row.turns, *e._CHAT[:7])),
            dict(turns=("我把这本书送你啦",), answers=((0, 5, 7),)),
            dict(turns=("小何把这本书送你啦",), answers=((0, 6, 8),)),
            dict(family="exchange_gift_receiver"),
            dict(family="exchange_loan_sender"),
            dict(family="else"),
            dict(answers=()),
            dict(answers=((0, 5, 6),)),
            dict(answers=((0, 4, 4),)),
            dict(answers=((1, 4, 6),)),
            dict(answers=((0, -1, 6),)),
            dict(answers=((0, 4, 9),)),
            dict(answer_as="missing"),
            dict(answer_as="peer"),
            dict(question=""),
            dict(question="🚲" * 17),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                e.audit(replace(row, **change))


if __name__ == "__main__":
    unittest.main()
