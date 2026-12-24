"""The user's original request and a later decision are independent evidence."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from natlife.choice_record import speech_record
from natlife.request_session import Record


def world():
    a = Record(78, 3, "none", 10, None, (3,), None, "ack", "plain", 3, "no_result")
    b = Record(78, 6, "none", 230, None, (3, 6), 0, "answer", "plain", 6, "retry", a)
    return NS(
        turn=6,
        active_role="none",
        request_record=b,
        system=NS(joint_voice=NS(say=lambda angle, *_: angle)),
    )


@pytest.mark.parametrize(
    "what,angle,turn,verified",
    [
        ("initial_request", "request_hold", 3, False),
        ("prior_request", "request_positive", 6, True),
        ("initial_done", "initial_hold", 3, False),
        ("request_owner", "request_owner", 6, True),
        ("prior_done", "choice_done", 6, True),
    ],
)
def test_initial_and_current(what, angle, turn, verified):
    c = world()
    old = c.request_record
    reply = speech_record(c, what, 78, 0, 240)
    assert reply.text == angle and reply.report()["origin"] == turn
    assert not reply.report()["executed"] and reply.report()["source_verified"] is verified
    assert reply.sources == ((3, 7) if turn == 3 else (3, 6, 7))
    assert c.request_record is old


def test_retry_cannot_rejuvenate_old_source():
    c = world()
    assert speech_record(c, "initial_done", 78, 0, 610) is None
    assert speech_record(c, "prior_done", 78, 0, 610).text == "choice_done"
    c.turn = 9
    assert speech_record(c, "initial_done", 78, 0, 250) is None
    assert speech_record(c, "prior_done", 78, 0, 250).text == "choice_done"


def test_attempt_does_not_prove_a_result():
    c = world()
    c.request_record = replace(c.request_record, result=None, decision="unverified")
    op = speech_record(c, "prior_done", 78, 0, 260).report()
    assert op["angle"] == "choice_failed"
    assert op["source_executed"] and not op["source_verified"] and not op["executed"]
    assert speech_record(c, "initial_request", 78, 0, 260).report()["source_intent"] == "no_result"
