"""Session tests for transient feedback, including source and lifetime boundaries."""

from dataclasses import replace
from types import SimpleNamespace as Ref

import pytest

from natlife.impulse_session import Context, Flow, step
from natlife.joint_session import Notion
from natlife.word_adjustment import Reading
from natlife.word_adjustment_session import (
    Signal,
    focus,
    nearby,
    observed,
    preference,
    propose,
    realize,
    tempo,
)


def make(t, code, role="none", when=1.0):
    return Notion(t, when, role, "talk", regulation=Signal(code, t))


def fake(rows, label, *, prior=False, turn=None, sends=0):
    turn = turn or rows[-1].turn
    flow = Flow(Context(turn=turn, day=4), (), 0, 0, 0, sends=sends, notions=rows)
    voice = Ref(spell=lambda args: "/".join(args))
    reader = Ref(read=lambda text, prev: Reading(label, prior, 1.0))
    return Ref(
        turn=turn,
        active_role="none",
        live_flow=flow,
        system=Ref(adjustment=Ref(reader=reader, voice=voice, recall=voice)),
    )


def test_view_refers_to_original_without_changing_its_lifetime():
    a = make(1, "lag")
    s = propose(fake([a], "what_speed"), "question", 4, 0, 95)
    v = observed(s.report(), 2)
    assert v.recalled and v.source == 1
    b = replace(make(2, "lag", when=95.0), regulation=v)
    rows = [a, b]
    assert list(nearby(rows, 2, 96)) == [a.regulation]
    c = fake(rows, "invert", prior=True)
    result = propose(c, "correction", 4, 0, 96)
    assert result.sources == (1, 2, 3)
    assert result.report()["aim"] == "down"
    assert propose(c, "correction", 4, 0, 161) is None
    assert propose(c, "correction", 5, 0, 96) is None
    assert propose(fake(rows, "invert", prior=True, sends=1), "correction", 4, 0, 96) is None
    assert propose(fake([b], "invert", prior=True), "correction", 4, 0, 96) is None


def test_concurrent_axes_do_not_reinstate_expired_or_revoked_feedback():
    rows = [make(1, "lag"), make(2, "long"), replace(make(3, "faster"), revoked=True)]
    assert focus(nearby(rows, 4, 55), "speed").source == 1
    assert focus(nearby(rows, 4, 55), "detail").source == 2
    assert not list(nearby(rows, 11, 55))
    assert preference(fake(rows, "other"), 4, 55) == (-1, 2)
    assert preference(fake(rows, "other", turn=6), 4, 55) is None
    assert preference(fake([make(1, "own_slow")], "other"), 4, 55) is None


@pytest.mark.parametrize(
    "k,sign",
    [
        ("lag", 1),
        ("faster", 1),
        ("rush", -1),
        ("slower", -1),
        ("own_fast", 0),
        ("other_slow", 0),
        ("quick", 0),
        ("thin", 0),
        ("why_rush", 0),
    ],
)
def test_autonomy_keeps_real_elapsed_time_and_the_learned_choice(k, sign):
    row = make(1, k)
    s = tempo([row], 1, "none", 11)
    assert (s > 1) - (s < 1) == sign
    assert (
        tempo([row], 1, "cat", 11) == tempo([row], 5, "none", 11) == tempo([row], 1, "none", 162) == 1.0
    )
    seen = []

    def advance(state, facts, dt):
        seen.append((facts[-2], dt))
        return Ref(state=state, act="stay", confidence=1, depth=2)

    f = replace(Flow.start(1), context=Context(turn=1), notions=(row,))
    assert step(Ref(advance=advance), f, 11).choice == "stay"
    step(Ref(advance=advance), replace(f, notions=()), 11)
    assert seen[0][1] == seen[1][1] == 10.0
    assert (seen[0][0] > seen[1][0]) - (seen[0][0] < seen[1][0]) == sign


def test_choice_never_truncates_or_picks_an_unfinished_option():
    rows = [("abcd", True), ("a", False), ("", True), ("xx", True), ("abcde", True)]
    for sign, i in [(1, 4), (-1, 3)]:
        line, report = realize(rows, (sign, 7), 0)
        assert line == rows[i]
        assert report["source"] == 7 and report["candidates"] == 3


def test_questions_do_not_become_preferences_or_suppress_ordinary_turns():
    c = fake([make(1, "shorter")], "what_speed")
    r = propose(c, "ask", 4, 0, 4)
    assert r.report()["origin"] == 0
    assert observed(r.report(), 2) is None
    assert r.sources == (2,)
