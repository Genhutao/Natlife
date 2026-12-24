"""The user can report, retract or revise a feeling without altering the speaker's name."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from natlife.joint_session import Notion
from natlife.relationship import RelationNet
from natlife.relationship_session import relate
from natlife.relationship_session import testimony as witnesses


def notion(turn, *, who="user", tone="cold", source="said", revoked=False):
    return Notion(
        turn, turn * 30, "none", "affection", relation=(who, who, tone, source), revoked=revoked
    )


def test_repetition_and_newer_conflict():
    a, b = notion(1), notion(2)
    rows = (a, notion(2, source="question"), notion(3, source="report", who="other"))
    assert witnesses(rows, 4, 120) == (a,)
    assert witnesses((a, b, notion(3, source="question")), 4, 120) == (a, b)
    updated = notion(3, tone="warm")
    assert witnesses((a, b, updated), 4, 120) == (updated,)
    assert witnesses((a, b, updated, notion(4)), 5, 150) == (notion(4),)
    assert not witnesses((a, b, notion(3, revoked=True, source="question")), 4, 120)
    assert not witnesses((a, notion(2, who="other", revoked=True, source="report")), 3, 120)
    assert witnesses((a, notion(2, source="question", revoked=True), updated), 4, 120) == (updated,)


def test_question_does_not_extend_evidence_lifetime():
    a = notion(1)
    b = replace(notion(6, source="question"), witnesses=(1, 6))
    assert witnesses((a, b), 7, 269.999) == (a,)
    assert not witnesses((a, b), 7, 270)
    assert not witnesses((a, b), 8, 240)


@pytest.fixture(scope="module")
def net():
    n = "n1_relationship_activity"
    if not (Path(__file__).resolve().parents[1] / "natlife" / "adapters" / (n + ".pt")).exists():
        pytest.skip("local checkpoint")
    return RelationNet.load(n)


def read(m, rows, t, without=""):
    f = NS(context=NS(day=48, turn=4), notions=rows, sends=0)
    c = NS(
        active_role="none", turn=4, live_flow=f, system=NS(joint_voice=NS(say=lambda angle, *_: angle))
    )
    return relate(c, m, t, 48, 1, 130, without=without)


def test_interference_and_ablation(net):
    a, b = notion(1), notion(2)
    rd = notion(3, who="other", source="report")
    question = notion(4, source="question", tone="warm")
    t = "我爱我自己吗"
    r = read(net, (a, b, rd, question), t)
    assert r.text == "user_known_hurt" and r.sources == (1, 2, 5)
    r = read(net, (a, b, rd, question), t, without="focus")
    assert r.text == "user_regard" and r.sources == (5,)
    r = read(net, (a, b, replace(rd, revoked=True), question), t)
    assert r.text == "user_regard" and r.sources == (5,)
    r = read(net, (a, b, rd, replace(question, relation=("user", "user", "warm", "said"))), t)
    assert r.text == "user_known_kind" and r.sources == (4, 5)


@pytest.mark.parametrize(
    "sentence,angle",
    [
        ("你爱你自己吗", "self_regard"),
        ("你爱我吗", "care_you"),
        ("我爱我自己吗", "user_regard"),
        ("你自己也会难过吗", "self_sad"),
        ("你会开心吗", "self_joy"),
        ("她问我你喜欢你自己吗", "quoted_self"),
        ("你喜欢我自己做的饭吗", "taste_dish"),
        ("你喜欢自己做饭吗", "cook"),
    ],
)
def test_directions(net, sentence, angle):
    r = read(net, (), sentence)
    assert r and r.text == angle and not r.report()["testimony"]
