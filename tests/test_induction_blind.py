"""The blind audit can be validated without local model weights."""

from collections import Counter
from dataclasses import replace

import pytest

from natlife.growth_language import EDGES, QUESTIONS, WIDTH, Reading
from natlife.growth_memory import Experience, Path, codes
from natlife.induction_blind import (
    controls,
    evidence_indices,
    execute,
    fingerprint,
    matches,
    score,
    suite,
)


def case(name):
    return next(c for c in suite() if c.case == name)


def test_fixture_frozen_and_well_formed():
    assert fingerprint() == "0eac8db33253862764592b614ae33bbfa51be8dbde6a1ab05d015a8f35e52fa5"
    examples = suite()
    assert Counter(x.domain for x in examples) == {"route": 144, "transfer": 112, "retention": 32}
    assert len({c.key for c in examples}) == len(examples)
    by_text = {}
    for c in examples:
        assert c.question.act in QUESTIONS
        assert c.clear_after < len(c.history) or not c.history
        assert all(1 <= j <= len(c.history) for j in evidence_indices(c))
        assert len(set(c.sources)) == len(c.sources)
        days = [line.day for line in (*c.history, c.question)]
        assert days == sorted(days)
        for line in (*c.history, c.question):
            assert matches(by_text.setdefault(line.text, line.oracle()), line)
            if line.act != "plain":
                assert 1 <= len(codes(line.subject)) <= WIDTH and line.subject in line.text
            if line.act in EDGES:
                assert 1 <= len(codes(line.value)) <= WIDTH and line.value in line.text
        if c.origin == "observed":
            assert c.history[c.sources[-1] - 1].value == c.answer
        if c.support:
            distinct = set()
            for kind, obs in c.support:
                a, b = c.history[kind - 1], c.history[obs - 1]
                assert (a.act, b.act) in {("type", "use"), ("type", "trait")}
                assert a.value == c.history[-1].value
                assert a.subject == b.subject and a.subject != c.question.subject
                assert a.subject not in distinct
                distinct.add(a.subject)
    assert len({line.text for line in controls()}) == 52


@pytest.mark.parametrize("name", ["empty", "one", "repeat", "no_bridge"])
def test_unrecognized_question_cannot_count_as_abstention(name):
    c = case(name)
    assert c.origin == "unknown"
    unknown = Reading("plain", "", "", 0.999, 0.0)
    result = score(c, unknown, None, [r.oracle() for r in c.history])
    assert not result["answer"]
    assert not result["faithful"]


def test_wrong_path_or_bad_evidence_is_not_grounded():
    c = case("newest")
    q = c.question.oracle()
    readings = [line.oracle() for line in c.history]
    path = Path(True, c.sources, (codes(c.answer),), 1.0)
    assert score(c, q, path, readings)["faithful"]
    wrong_path = score(c, q, replace(path, sources=(2,)), readings)
    assert wrong_path["answer"] and not wrong_path["faithful"]
    readings[0] = replace(readings[0], value="无效")
    assert not score(c, q, path, readings)["faithful"]


def test_inference_and_observation_not_interchangeable():
    c = case("spread")
    q = c.question.oracle()
    readings = [line.oracle() for line in c.history]
    p = Path(False, c.sources, (), 1.0, {"turns": c.support}, codes(c.answer))
    assert score(c, q, p, readings)["faithful"]
    assert not score(c, q, replace(p, trend={"turns": c.support[:-1]}), readings)["faithful"]
    mistake = replace(p, settled=True, words=(codes(c.answer),))
    result = score(c, q, mistake, readings)
    assert result["answer"] and not result["mode"] and not result["faithful"]


def test_end_to_end_never_fills_missing_slots_from_gold():
    c = case("spread")
    received = []

    class Fake:
        def record(self, state, r, day, turn, without):
            received.append(r)
            return Experience()

        def query(self, *args, **kwargs):
            raise AssertionError("a missing question was replaced with a gold label")

    absent = Reading("plain", "", "", 1.0, 0.0)
    rows = {line.text: absent for line in (*c.history, c.question)}
    assert not execute(Fake(), c, rows)["question"]
    assert received == [absent] * len(c.history)
