"""Independent replay of generated utterances, including revisions and mention offsets."""

import re
import unittest
from collections import Counter
from dataclasses import replace
from functools import cache
from random import Random
from string import Formatter

from natlife import participant_lessons as p


def options(texts):
    return "(?:" + "|".join(re.escape(t) for t in texts) + ")"


def match_form(template, prefix, suffix, people, objects):
    fragments = [options(prefix)]
    for literal, field, _, _ in Formatter().parse(template):
        fragments.append(re.escape(literal))
        if field is not None:
            vocab = objects if field == "o" else people
            fragments.append(f"(?P<{field}>{vocab})")
    fragments.append(options(suffix))
    return re.compile("".join(fragments))


@cache
def patterns(relation):
    people = options((*p._NAMES, "我", "你", "这位朋友", "这位"))
    things = options(relation.objects)
    prefix = (*p._BEFORE, *p._FIRST, *p._REPLACE)
    facts = [match_form(t, prefix, ("。", ""), people, things) for t in relation.facts]
    questions = {
        slot: [match_form(t, p._OPEN, p._END, people, things) for t in getattr(relation, slot)]
        for slot in ("sender", "receiver", "item")
    }
    references = [re.compile(re.escape(t).replace(r"\{\}", f"({people})")) for t in p._TOPIC]
    return facts, questions, references


def read(forms, text):
    for form in forms:
        match = form.fullmatch(text)
        if match is not None:
            return match
    return None


def replay(row):
    # Reconstruct the question and all active assertions without using answer labels,
    # answer offsets, the RNG seed, or the generator's internal event tuples.
    _, domain, slot = row.family.split("_")
    rel = next(r for r in p._RELATIONS if r.domain == domain)
    facts, questions, references = patterns(rel)
    question = read(questions[slot], row.question)
    if question is None:
        raise AssertionError(row.question)
    anchors = question.groupdict()
    asked = {"sender": "s", "receiver": "r", "item": "o"}[slot]
    active = []
    pending = None
    for i, text in enumerate(row.turns):
        intro = read(references, text)
        if intro is not None:
            pending = intro[1], (i, *intro.span(1))
            continue
        parsed = read(facts, text)
        if parsed is None:
            raise AssertionError(text)
        fact = {key: (word, (i, *parsed.span(key))) for key, word in parsed.groupdict().items()}
        for key in ("s", "r"):
            if fact[key][0] in ("这位", "这位朋友"):
                if pending is None:
                    raise AssertionError(text)
                fact[key] = pending
                pending = None
        if text.startswith(p._REPLACE):
            old = active.pop()
            if any(old[k][0] != fact[k][0] for k in anchors) or old[asked][0] == fact[asked][0]:
                raise AssertionError("correction did not replace the answer")
        active.append(fact)
    candidates = [f[asked] for f in active if all(f[key][0] == name for key, name in anchors.items())]
    if not candidates:
        return "missing", ()
    ((word, span),) = candidates
    return {"我": "peer", "你": "self"}.get(word, "copy"), (span,)


class ParticipantTest(unittest.TestCase):
    def test_replay_all_sources(self):
        rng = Random(4219)
        by_family = Counter()
        labels = Counter()
        replacements = 0
        references = 0
        for _ in range(3200):
            row = p.sample(rng)
            p.audit(row)
            by_family[row.family] += 1
            labels[row.answer_as] += 1
            replacements += any(t.startswith(p._REPLACE) for t in row.turns)
            references += any("这位" in t for t in row.turns)
            self.assertEqual(replay(row), (row.answer_as, row.answers), row)
        self.assertEqual(len(by_family), 27)
        self.assertGreater(min(by_family.values()), 40)
        self.assertEqual(set(labels), {"self", "peer", "copy", "missing"})
        self.assertGreater(min(labels.values()), 250)
        self.assertGreater(replacements, 300)
        self.assertGreater(references, 250)

    def test_reproducible(self):
        a, b = Random(872), Random(872)
        self.assertEqual([p.sample(a) for _ in range(32)], [p.sample(b) for _ in range(32)])

    def test_audit_rejects_invalid_span_and_perspective(self):
        rng = Random(122)
        row = p.sample(rng)
        while row.answer_as != "peer":
            row = p.sample(rng)
        with self.assertRaises(ValueError):
            p.audit(replace(row, answer_as="self"))
        with self.assertRaises(ValueError):
            p.audit(replace(row, answer_as="missing"))
        with self.assertRaises(ValueError):
            p.audit(replace(row, answers=((len(row.turns), 0, 1),)))
        with self.assertRaises(ValueError):
            p.audit(replace(row, question="长" * 65))
