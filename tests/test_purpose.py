"""A proposal, a guess, testimony, and delivery must have distinct warrants."""

from types import SimpleNamespace as NS

import pytest

from natlife.action_follow import Action, observe_action, recent
from natlife.purpose_session import amend, phase, profile, topic


@pytest.mark.parametrize("act", ["attribute", "check", "guess", "suppose"])
def test_mention_is_not_testimony(act):
    task = Action(1, 0, "math", decision="tease")
    item = amend(task, act, "meaning", "none", 2)
    assert item.told == item.completed == 0
    assert item.candidate == "meaning" and not item.supporting
    assert phase(item, 2) == ("guess" if act == "guess" else "possible")
    assert amend(item, "confirm", "speed", "none", 3) == item
    assert amend(item, "confirm", "meaning", "none", 4) == item
    confirmed = amend(item, "confirm", "meaning", "none", 3)
    if act == "attribute":
        assert confirmed == item
    else:
        assert confirmed.supporting == (2, 3) and confirmed.cause == "meaning"
        assert confirmed.completed == 0 and task.cause == "none"


def test_denied_does_not_erase_different_positive():
    task = Action(1, 0, "math", decision="describe")
    a = amend(task, "state", "choice", "none", 2)
    b = amend(a, "deny", "none", "speed", 3)
    assert b.cause == "choice" and b.supporting == (2,) and b.excluded == (("speed", 3),)
    c = amend(b, "replace", "speed", "choice", 4)
    assert c.cause == "speed" and c.supporting == (4,) and c.excluded == (("choice", 4),)
    d = amend(c, "withdraw", "none", "none", 5)
    assert d.cause == "none" and not d.supporting and d.excluded == c.excluded
    assert c.told == 4 and a.excluded == ()


def test_silent_proposal_idle_and_completion():
    record = NS(turn=1, decision="quiet", program=NS(display=lambda: "17×9"), refs=(1,), role="none")
    c = NS(active_role="none", turn=1, system=NS(purpose=True), request_record=record)
    op = dict(
        action="quiet",
        recognized=True,
        executed=False,
        verified=False,
        committed=True,
        prior=False,
        testimony=("state", "meaning", "none"),
    )
    out = dict(style="request", text="", operation=op)
    ledger = observe_action(None, 40, c, out, 10.0)
    (item,) = ledger
    assert item.turn == item.told == 1 and item.cause == "meaning"
    assert topic(item) == "「17×9」" and not item.completed and profile(item) == "unresolved"
    flow = NS(actions=ledger, context=NS(day=40, turn=1))
    idle = observe_action(flow, 40, c, dict(tick=True, text="", voluntary=False), 20.0)
    assert idle == ledger
    assert not recent(flow, 41, 1, 10.0) and not recent(flow, 40, 1, 731.0)
    c.turn = 2
    record.turn, record.refs = 2, (1, 2)
    retry = dict(op, action="answer", executed=True, verified=True, prior=True)
    (received,) = observe_action(flow, 40, c, dict(out, text="153", operation=retry), 21.0)
    assert (received.completed, received.turn, received.told) == (2, 1, 1)
    assert received.cause == "meaning" and received.refs == (1, 2)
    assert profile(received) == "math"
    assert not item.completed
    assert not observe_action(flow, 40, c, dict(out, operation=dict(action="cancel")), 21.0)
    c.active_role = "cat"
    assert not observe_action(flow, 40, c, dict(text="喵", style="theatre"), 21.0)


def test_idle_cannot_supply_a_positive():
    item = amend(Action(1, 4, "copy"), "guess", "attention", "none", 2)
    c = NS(active_role="none", turn=2, system=NS(purpose=True))
    f = NS(actions=(item,), context=NS(day=4, turn=2))
    idle = observe_action(f, 4, c, dict(tick=True, text="对", voluntary=True), 11.0)
    assert idle[0] == item and idle[0].told == 0 and idle[1].kind == "initiative"
    assert not recent(NS(actions=(item,), context=NS(day=4, turn=10)), 4, 10, 10.0)
