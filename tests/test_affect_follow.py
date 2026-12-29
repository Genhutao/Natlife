"""Affective ellipsis grounded in delivered conversation-local evidence."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from natlife.affect_follow import NAME, Trace, accept, propose
from natlife.affect_follow_check import DAY, QUESTION, conversation, respond, system
from natlife.affect_follow_eval import SOURCES, excluded, key
from natlife.affect_follow_transfer import checks


@pytest.fixture(scope="module")
def net():
    required = (
        NAME,
        "n1_affective_temporal_situations",
        "n1_affective_reception_questions",
        "n1_affective_shift_voice",
        "n1_affective_v2",
        "n1_affective_voice",
        "n1_turn_link_final",
        "n1_word_inquiry",
    )
    root = Path(__file__).resolve().parents[1] / "natlife" / "adapters"
    if any(not (root / (item + ".pt")).exists() for item in required):
        pytest.skip("local affect and word-inquiry weights are optional")
    torch.set_num_threads(1)
    return system(NAME)


def test_punctuation_has_an_independent_holdout_key():
    assert key("？") == key("?") and key("?") != key("??")
    assert key("？") in excluded()
    assert key("甲？") == key("甲！")


@pytest.mark.parametrize(("text", "expected"), SOURCES)
def test_exact_question_without_echoing_an_attribution(net, text, expected):
    cue = net.affect_follow.read(text, source=True)
    selected = "".join(map(chr, cue.span)) if cue.score >= 0.94 else ""
    assert selected == expected


def test_question_then_readback_has_two_distinct_sources(net):
    c = conversation(net)
    original = c.affect_trace
    before = original.rows.clone()
    first = respond(c, "？", 6.0, 1)
    assert first["report"]["angle"] == "comfort" and first["sources"] == (1, 2)
    assert "陪" in first["line"] and c.affect_follow_trace.origin == 1
    reply = respond(c, QUESTION, 7.0, 2)
    assert reply["report"]["origin"] == 1 and reply["sources"] == (1, 2, 3)
    assert SOURCES[0][1] in reply["line"] and first["line"] not in reply["line"]
    assert c.affect_follow_trace is None
    assert c.affect_trace is original and torch.equal(c.affect_trace.rows, before)
    assert not propose(c, QUESTION, DAY, 0, 8.0)


@pytest.mark.parametrize(
    "reply",
    (
        "难过的时候也不必急着振作。你想说多久都行。",
        "听到你说难过，我想先陪你待一会儿。",
    ),
)
def test_comfort_followup_survives_nonquestion_empathy_variants(net, reply):
    c = conversation(net, reply=reply, mood="sad")
    assert net.affect_follow.read(reply, source=True).move == "pass"
    result = respond(c, "能安慰安慰我吗？", 6.0, 1)
    assert result and result["report"]["move"] == "comfort" and result["sources"] == (1, 2)
    assert result["line"] and "不用谢" not in result["line"] and "不客气" not in result["line"]


def test_plain_statements_do_not_create_a_question(net):
    c = conversation(net, reply="我在。")
    assert not propose(c, QUESTION, DAY, 1, 6.0)
    response = respond(c, "？", 6.0)
    assert response and not c.affect_follow_trace
    assert not propose(c, QUESTION, DAY, 1, 7.0)


def test_contrastive_context_and_expiry(net):
    rows = checks(net)
    controls = [r for r in rows if r["group"] != "rephrase"]
    assert len(controls) == 21
    assert all(r["ok"] for r in controls), [r for r in controls if not r["ok"]]


@pytest.mark.parametrize(
    "text",
    (
        "我今天情绪不太对",
        "我现在好多了。",
        "我不觉得难受，我挺开心的。",
        "先别分析，听我讲吧。",
        "你先听我说，别急着想办法",
        "我不是不想听建议",
        "现在我需要点儿建议。",
        "行了，换个话题吧。",
        "我刚刚说了什么事情？",
        "她说她不需要建议",
        "请复述我刚才说的话",
        "你喜欢吃什么？",
        "不演了",
    ),
)
def test_new_report_or_other_dialogue_act_remains_available(net, text):
    c = conversation(net)
    assert not propose(c, text, DAY, 2, 6.0)


@pytest.mark.parametrize(
    "text,move",
    (
        ("你没听对。", "repair"),
        ("能安慰安慰我吗？", "comfort"),
        ("抱抱我好不好", "comfort"),
        ("你这是在问我吗", "doubt"),
    ),
)
def test_objection_comfort_and_doubt(net, text, move):
    c = conversation(net)
    result = respond(c, text, 6.0, 1)
    assert result["report"]["move"] == move and result["sources"] == (1, 2)


def test_speculation_does_not_publish_a_recall_address(net):
    c = conversation(net)
    candidate = propose(c, "？", DAY, 1, 6.0)
    assert c.affect_follow_trace is None and c.witness is None
    assert isinstance(candidate.witness, Trace)
    c.turn += 1
    c.witness = candidate.witness
    out = dict(
        ended=True, outgoing=True, text=candidate.text, style="word_use", operation=candidate.report()
    )
    assert accept(c, out, DAY, 6.1) is c.witness
    for edit in (
        dict(outgoing=False),
        dict(ended=False),
        dict(text=""),
        dict(style="other"),
        dict(corrected=True),
        dict(tick=True),
        dict(operation={}),
        dict(operation={**candidate.report(), "origin": 8}),
    ):
        assert accept(c, {**out, **edit}, DAY, 6.1) is None
    assert accept(c, out, DAY + 1, 6.1) is None
    assert accept(c, out, DAY, 130) is None
    c.active_role = "cat"
    assert not accept(c, out, DAY, 6.1)


def test_edited_pending_and_undelivered_entries_cannot_answer(net):
    c = conversation(net)
    c.live_flow = replace(c.live_flow, notions=(SimpleNamespace(revoked=True, turn=1),))
    assert propose(c, "？", DAY, 0, 6) is None
    c = conversation(net)
    c.suspended = object()
    assert propose(c, "？", DAY, 0, 6) is None
    c = conversation(net)
    c.tape = replace(c.tape, answer=())
    assert propose(c, "？", DAY, 0, 6) is None
