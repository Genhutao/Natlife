"""Test cue continuity without a journal or saved weights."""

from types import SimpleNamespace as NS

import pytest

from natlife.imitation import Cue
from natlife.imitation_session import compound, respond
from natlife.joint_session import Notion, remember


def session():
    flow = NS(
        context=NS(day=7, turn=1),
        sends=0,
        notions=(Notion(1, 10, "none", "talk", origin=1, sound="meow"),),
    )
    return NS(
        turn=1,
        live_flow=flow,
        active_role="none",
        floor_action="pass",
        simulation=None,
        suspended=False,
        delayed=None,
    )


def say(c, act="twice", sound="previous", day=7, now=15):
    reader = NS(read=lambda t: Cue(act, sound, 0.998))
    voice = NS(spell=lambda k: " ".join(k))
    return respond(c, reader, voice, "test", day, 0, now)


def commit(c, v):
    flow = c.live_flow
    c.turn += 1
    out = dict(operation=v.report(), sources=v.sources, style="imitation")
    flow.notions = remember(flow, 7, c, out, NS(mood="neutral", topic=None), 15 + c.turn)
    flow.context.turn = c.turn


def test_imitation_roots_are_concepts_and_do_not_get_renewed():
    c = session()
    for i in range(4):
        v = say(c, now=22 + i)
        assert v.report()["sound"] == "meow" and v.report()["origin"] == 1
        assert v.sources == tuple(dict.fromkeys((1, c.turn, c.turn + 1)))
        commit(c, v)
    assert not say(c, now=28)


def test_switch_and_stop():
    c = session()
    v = say(c, "once", "bark")
    assert v.sources == (2,)
    commit(c, v)
    w = say(c, "stop", now=19)
    assert w.sources == (2, 3) and not w.report()["performed"]
    assert w.report()["sound"] == "bark"
    commit(c, w)
    assert not say(c, now=24)


@pytest.mark.parametrize(
    "attr,val",
    [
        ("floor_action", "listen"),
        ("floor_action", "quiet"),
        ("suspended", True),
        ("simulation", True),
        ("delayed", True),
    ],
)
def test_never_take_over_an_existing_hold(attr, val):
    c = session()
    setattr(c, attr, val)
    assert not say(c, "once", "meow")


def test_context_boundaries():
    c = session()
    assert not say(c, day=8)
    assert not say(c, now=160)
    assert not say(c, now=9)
    c.active_role = "cat"
    assert not say(c)
    c.active_role = "none"
    c.live_flow.sends = 1
    assert not say(c)
    c.live_flow.sends = 0
    c.turn = c.live_flow.context.turn = 2
    assert not say(c)


def test_compound_role_command_keeps_sound_and_followup_question():
    assert compound("喵一声，然后问我今天怎么样。") == ("once", "meow", "今天怎么样？")
    c = session()
    c.active_role = "cat"
    c._origin = lambda track: 1
    reader = NS(read=lambda text: None)
    voice = NS(spell=lambda key: "喵～我在呢。")
    answer = respond(c, reader, voice, "喵一声，然后问我今天怎么样。", 7, 0, 15)
    assert answer is not None
    assert answer.text.endswith("今天怎么样？") and answer.text.startswith("喵")
    assert answer.report()["question"] is True and answer.report()["sound"] == "meow"
    assert answer.sources == (1, 2)
