"""Evidence scope across adjoining memories. A retrieval has no execution interface."""

from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace as NS

import pytest

from natlife.joint_session import Notion
from natlife.moment import Question
from natlife.moment_session import (
    feelings,
    recall,
    report_feeling,
    report_task,
    snapshots,
    versions,
)
from natlife.request_program import compile_atoms
from natlife.request_session import Record


def problem(t, op, second, value=None):
    program = compile_atoms((Fraction(20), op, Fraction(second)))
    return Record(
        85,
        t,
        "none",
        t * 30,
        program,
        tuple(range(1, t + 1)),
        value,
        "answer" if value is not None else "ack",
        "plain",
        t,
    )


def revise(old, t, op, second, value=None):
    items, cut = snapshots(old, 85, "none", t, t * 30, revision=True)
    return replace(problem(t, op, second, value), versions=items, truncated=cut)


def edit():
    a = problem(1, "times", 3, 60)
    b = revise(a, 2, "split", 5, 4)
    return revise(b, 3, "plus", 7, 27)


@pytest.mark.parametrize(
    "when,expr,n", [("first", "20×3", "60"), ("previous", "20÷5", "4"), ("latest", "20+7", "27")]
)
def test_versions(when, expr, n):
    series = versions(edit(), 85, "none", 4, 148)
    x = series.pick(when)
    assert report_task(x, when, "formula")[1] == (expr,)
    assert report_task(x, when, "value")[1] == (n,)
    assert report_task(series.pick("compare"), "compare", "value") == ("both", ("60", "27"), (1, 2, 3))
    assert all(not row.versions and not row.initial for row in series.cells[:-1])


@pytest.mark.parametrize(
    "x,y,act", [(0, 0, "both"), (None, None, "neither"), (None, 6, "wait_first"), (0, None, "waiting")]
)
def test_missing_or_zero(x, y, act):
    a, b = problem(1, "minus", 20, x), problem(2, "minus", 14, y)
    assert report_task((a, b), "compare", "value")[0] == act


def test_newer_activity_does_not_renew_a_past_event():
    row = edit()
    assert not versions(row, 86, "none", 4, 120).cells
    assert not versions(row, 85, "cat", 4, 120).cells
    assert not versions(row, 85, "none", 8, 220).pick("first")
    assert not versions(row, 85, "none", 4, 630).pick("first")
    assert versions(row, 85, "none", 4, 629.9).pick("first")[0].turn == 1
    revision = revise(row, 8, "times", 4, 80)
    assert revision.truncated and [q.turn for q in revision.versions] == [2, 3]
    assert not versions(revision, 85, "none", 9, 270).pick("first")


def opinion(t, polarity="cold", evidence="said", owner="user", revoked=False):
    return Notion(
        t, t * 30, "none", "affection", relation=(owner, owner, polarity, evidence), revoked=revoked
    )


def test_corrections_and_independent_evidence():
    cases = [
        opinion(1),
        opinion(2),
        opinion(3, evidence="question"),
        opinion(4, owner="other"),
        opinion(5, "warm"),
    ]
    s = feelings(cases, 6, 180)
    assert report_feeling(s.pick("compare"), "compare") == ("uplift", (), (1, 2, 5))
    assert report_feeling(s.pick("previous"), "previous") == ("hurt", (), (1, 2))
    assert report_feeling(s.pick("latest"), "latest") == ("kind", (), (5,))
    assert not feelings(cases + [opinion(6, revoked=True)], 7, 210).cells
    assert not feelings(cases, 8, 240).pick("first")
    assert not feelings(cases, 6, 270).pick("first")


def test_adjacent_follow_is_not_a_fresh_task():
    row = edit()
    f = NS(notions=[Notion(3, 90, "none", "request")], context=NS(day=85, turn=3), sends=0)
    c = NS(active_role="none", turn=3, live_flow=f, request_record=row)
    voice = NS(say=lambda when, act, role, v, *args: "/".join(args))
    net = NS(read=lambda text: Question("previous", "follow", 0.999))
    p = recall(c, net, voice, "ignored", 85, 0, 95)
    assert p.text == "20÷5" and p.sources == (1, 2, 3, 4)
    assert not p.report()["executed"] and c.request_record is row
    f.sends = 1
    assert not recall(c, net, voice, "ignored", 85, 0, 95)
    f.sends = 0
    f.notions = [Notion(3, 90, "none", "talk")]
    assert not recall(c, net, voice, "ignored", 85, 0, 95)


@pytest.mark.parametrize(
    "signs,label",
    [
        ("-+-", "return_hurt"),
        ("+-+", "return_kind"),
        ("-++-", "return_hurt"),
        ("--++--", "return_hurt"),
        ("-+-+", "vary_kind"),
        ("+-+-", "vary_hurt"),
        ("-+-+-", "vary_hurt"),
        ("+++", "stable_kind"),
        ("--", "stable_hurt"),
    ],
)
def test_reversals_are_visible_even_if_the_endpoints_match(signs, label):
    rows = [opinion(i, "warm" if s == "+" else "cold") for i, s in enumerate(signs, 1)]
    s = feelings(rows, len(rows) + 1, 190)
    assert report_feeling(s.pick("compare"), "compare") == (label, (), tuple(range(1, len(rows) + 1)))
    if "+" in signs and "-" in signs:
        assert s.pick("previous")[-1][-1].relation[2] != s.pick("latest")[-1][-1].relation[2]


def test_missing_version_does_not_drop_promote_or_renew_an_in_character_request():
    from natlife.action_follow import Action, observe_action

    record = Action(1, 12, "math", role="cat", decision="tease")
    flow = NS(context=NS(day=85, turn=1), actions=(record, replace(record, role="none")))
    c = NS(active_role="cat", turn=2)
    op = dict(anchor="moment", field="formula", discussed=0)
    out = dict(style="conversation", operation=op, text="...")
    assert observe_action(flow, 85, c, out, 30) == (record,)
    assert not observe_action(flow, 85, c, out, 733)
    assert not observe_action(flow, 86, c, out, 30)
    op["field"] = "regard"
    assert not observe_action(flow, 85, c, out, 30)


def test_question_with_missing_memory_never_gets_a_fictitious_witness():
    from natlife.choice_record import speech_record

    voice = NS(say=lambda when, act, role, v, *args: act)
    c = NS(
        system=NS(moment=True, moment_voice=voice),
        active_role="none",
        turn=8,
        live_flow=None,
        request_record=problem(1, "times", 3, 60),
    )
    reply = speech_record(c, "prior_formula", 85, 0, 280)
    assert reply.text == "unknown" and reply.sources == (9,)
    assert not reply.report()["selected"] and not reply.report()["executed"]
    assert not reply.report()["discussed"]
    assert speech_record(c, "prior_done", 85, 0, 280) is None
