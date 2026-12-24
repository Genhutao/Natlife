"""Assertions use generated replies and independently reported source indices."""

from fractions import Fraction
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from natlife.action_follow import Action
from natlife.joint_session import Notion
from natlife.timeline import symbols
from natlife.word_episode import Query
from natlife.word_episode_session import perform
from natlife.word_use_session import voice_origin


class Voice:
    def line(self, key, variant, *args):
        return " ".join([key, *args])


def bind(rows, actions=(), turn=3):
    flow = NS(context=NS(day=23, turn=turn), notions=rows, actions=actions, sends=0)
    system = NS(episode=NS(read=lambda *_: None), episode_voice=Voice(), episode_axis=None)
    return NS(live_flow=flow, active_role="none", turn=turn, system=system)


def sound(turn, label, n="once", origin=None):
    return Notion(turn, turn + 10, "none", "talk", sound=label, vocal_count=n, origin=origin or turn)


def invoke(c, op, time, now=20):
    c.system.episode = NS(read=lambda *_: Query(op, time, "none", 0.99))
    return perform(c, "t", 23, 0, now, voice_origin(c, 23, now))


def test_comparison_uses_performances_not_the_last_question():
    s = bind(
        [
            sound(1, "bark", "twice"),
            sound(2, "meow"),
            Notion(3, 14, "none", "talk", witnesses=(1, 2, 3), axis="count"),
        ]
    )
    compare = invoke(s, "same_sound", "pair")
    assert compare.text == "different bark meow" and compare.sources == (1, 2, 4)
    assert invoke(s, "same_count", "pair").text == "different twice once"
    assert voice_origin(s, 23, 20) == ("meow", (2, 3), 2)
    assert not voice_origin(s, 23, 166)[0]


def test_ellipsis_witness_and_last_property():
    s = bind(
        [
            sound(1, "bark", "twice"),
            sound(2, "meow"),
            Notion(3, 14, "none", "talk", witnesses=(2, 3), axis="count"),
        ]
    )

    def decide(text, key):
        return Query("how_many" if key == "count" else "heard", "first", "none", 0.99)

    s.system.episode_axis = NS(query=decide)
    a = perform(s, "t", 23, 0, 20, voice_origin(s, 23, 20))
    assert a.text == "first twice" and a.sources == (1, 3, 4)
    s.live_flow.sends = 1
    assert not perform(s, "t", 23, 0, 20, voice_origin(s, 23, 20))


@pytest.mark.parametrize("kind", ["missing", "different_role", "expired", "different_day"])
def test_only_valid_witness_counts(kind):
    s = bind([sound(1, "bark")])
    now = 20
    if kind == "missing":
        s.live_flow.notions = []
    if kind == "different_role":
        s.active_role = "cat"
    if kind == "expired":
        now += 800
    if kind == "different_day":
        s.live_flow.context.day -= 1
    s._origin = lambda track: None
    a = invoke(s, "heard", "first", now)
    assert not a.details["supported"] and a.sources == (4,)


def test_recall_does_not_evaluate_any_program():
    acts = [Action(i, 10 + i, "math", tuple(symbols(v))) for i, v in ((1, "31+2"), (2, "54+88"))]
    s = bind([], acts)
    s.request_record = NS(
        day=23,
        turn=2,
        time=12,
        role="none",
        refs=(2,),
        program=NS(display=lambda: "54+88", surface=(Fraction(54), "plus", Fraction(88))),
    )
    with patch("natlife.request_program.execute", side_effect=AssertionError("read must not execute")):
        v = invoke(s, "operands", "latest")
        assert v.text == "number_pair 54 88" and v.sources == (2, 4)
        assert invoke(s, "prior_task", "previous").text == "prior_task 31+2"
        assert invoke(s, "tasks", "pair").text == "tasks 31+2 54+88"
        assert not invoke(s, "withhold", "latest").details["executed"]
        assert not invoke(s, "tasks", "pair", 900)
    assert s.live_flow.actions == acts
