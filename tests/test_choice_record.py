from dataclasses import replace
from types import SimpleNamespace

import pytest

from natlife.choice_record import speech_record
from natlife.request_session import Record


def session(instruction="permission", decision="tease", result=None):
    record = Record(25, 5, "cat", 40, None, (1, 5), result, decision, "plain", 5, instruction)
    voice = SimpleNamespace(say=lambda act, *args: act)
    return SimpleNamespace(
        request_record=record, system=SimpleNamespace(joint_voice=voice), active_role="cat", turn=6
    )


@pytest.mark.parametrize(
    "decision,result",
    [("answer", 12), ("tease", None), ("decline", None), ("ack", None), ("unverified", None)],
)
def test_instruction_independent_from_observed_result(decision, result):
    c = session(decision=decision, result=result)
    rec = c.request_record
    a = speech_record(c, "prior_request", 25, 1, 56)
    b = speech_record(c, "prior_done", 25, 1, 56)
    assert a.report()["angle"] == "request_optional"
    assert not a.report()["executed"] and not b.report()["executed"]
    assert b.report()["source_verified"] == (result is not None)
    assert b.report()["source_executed"] == (decision in ("answer", "unverified"))
    assert b.sources == a.sources == (1, 5, 7)
    assert c.request_record is rec
    assert speech_record(c, "prior_done", 25, 1, 640) is None
    assert speech_record(c, "prior_done", 26, 1, 60) is None
    c.active_role = "none"
    assert speech_record(c, "prior_done", 25, 1, 60) is None
    c.active_role = "cat"
    c.turn = 11
    assert speech_record(c, "prior_done", 25, 1, 60) is None


def test_conversation_reports_source_without_reexecuting():
    from natlife.joint_session import communicate

    c = session()
    for intent in ("prior_request", "prior_done", "inverse_request"):
        q = SimpleNamespace(act=intent, valid=True, score=0.998)
        details = communicate(c, q, 25, 3, 60).report()
        assert details["confidence"] == q.score
        assert details["origin"] == 5 and not details["executed"]
        assert details["source_decision"] == "tease"
        q.score = 0.5
        assert communicate(c, q, 25, 1, 61) is None


def test_zero_and_change_of_instruction():
    c = session("plain", "answer", 0)
    assert speech_record(c, "prior_done", 25, 1, 50).text == "choice_done"
    assert speech_record(c, "prior_request", 25, 1, 50).text == "request_positive"
    c.request_record = replace(c.request_record, instruction="no_result")
    assert speech_record(c, "prior_request", 25, 1, 50).text == "request_hold"
    assert speech_record(c, "prior_done", 25, 1, 50).text == "choice_done"
