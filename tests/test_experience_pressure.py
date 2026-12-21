"""Pressure fixtures and scoring need no saved N1 weights."""

from natlife.experience_pressure import judge, scenarios, unrelated
from natlife.growth_memory import Path, codes


def case(domain, name):
    return next(c for c in scenarios(0, "compact") if c.domain == domain and c.case == name)


def test_distractors_are_distinct_and_earliest_has_first_gold_source():
    assert len({unrelated(i) for i in range(4352)}) == 4352
    c = case("earliest", "noise_128")
    assert c.sources == (1,) and c.history[0].value == c.answer != c.history[-1].value
    q = c.question.oracle()
    parsed = [x.oracle() for x in c.history]
    wrong = Path(True, (len(parsed),), (codes(c.history[-1].value),), 0.99)
    assert judge(c, parsed, q, wrong)["wrong_claim"] == 1
    miss = judge(c, parsed, q, Path(False, (), (), 1.0))
    assert miss["miss"] and not miss["faithful"]
    assert judge(c, parsed, q, Path(True, (1,), (codes(c.answer),), 0.99))["faithful"]


def test_missing_evidence_is_not_correct_forgetting():
    c = case("time", "ordinary_24")
    parsed = [x.oracle() for x in c.history]
    path = Path(False, (), (), 1.0)
    assert judge(c, parsed, c.question.oracle(), path)["faithful"]
    parsed[0] = parsed[-1]
    assert not judge(c, parsed, c.question.oracle(), path)["faithful"]


def test_revision_support_refers_to_new_outcomes_after_a_second_overflow():
    c = case("revision", "move_2176")
    assert len(c.support) == 5
    for category, trait in c.support:
        a, b = (c.history[k - 1] for k in (category, trait))
        assert a.subject == b.subject
        assert b.value == c.answer
        assert category - trait > 2176
    parsed = [x.oracle() for x in c.history]
    q = c.question.oracle()
    stale = Path(False, c.sources, (), 1.0, {"turns": [(1, 2)]}, codes(c.answer))
    assert not judge(c, parsed, q, stale)["faithful"]
    correct = Path(False, c.sources, (), 1.0, {"turns": c.support}, codes(c.answer))
    assert judge(c, parsed, q, correct)["faithful"]
