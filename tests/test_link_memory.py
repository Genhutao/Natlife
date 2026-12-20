"""Evidence paths, persistence, expiry, ambiguity and session correction for joined recall."""

from random import Random

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.link_audit import CASES, EPISODES, day, join
from natlife.link_readout import EvidenceReadout, Pending
from natlife.link_refinement import refine
from natlife.neural_dialogue import Conversation, NeuralDialogue
from natlife.timeline import DAYS, FIELDS, symbols
from natlife.trace_memory import Timeline


def test_pending_dates_are_absolute():
    a = torch.zeros(DAYS)
    a[24] = 1
    pending = Pending(torch.ones(FIELDS), a, day(0), 2)
    assert pending.advance(day(4)).argmax() == 28
    assert pending.advance(day(8)).count_nonzero() == 0
    assert pending.advance(day(120)).count_nonzero() == 0
    assert pending.advance(day(0)).argmax() == 24
    with pytest.raises(ValueError):
        pending.advance(day(-1))


def test_symmetric_readout_does_not_use_a_preferred_day():
    m = EvidenceReadout()
    features = torch.randn(9, DAYS, 7)
    positions = torch.randperm(DAYS)
    direct = m(features)
    permuted = m(features[:, positions])
    torch.testing.assert_close(direct[:, :DAYS][:, positions], permuted[:, :DAYS])
    torch.testing.assert_close(direct[:, -1], permuted[:, -1])
    m(torch.zeros_like(features)).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_mixed_supervision_valid_labels():
    rng = Random(88)
    modes = set()
    for _ in range(3072):
        r = refine(rng)
        modes.add(r.kind)
        assert len(list(symbols(r.text))) <= 94
        assert r.item in r.text and r.cue in r.text
        if r.kind == 1:
            assert r.target != r.key and min(r.target, r.key) >= 0
        if r.kind == 6:
            assert r.item
    assert modes == set(range(8))


@pytest.fixture(scope="module")
def model():
    if not (ROOT / "adapters" / "n1_focused_link.pt").exists():
        pytest.skip("local neural weights unavailable")
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield NeuralDialogue.load("n1_attentive", associative=True)
    finally:
        torch.set_num_threads(n)


@torch.inference_mode()
def test_direct_recall_and_ambiguity(model):
    session = Timeline(model.calendar)
    for tick, text in EPISODES:
        session.record(text, day(tick))
    for q, want, refs in CASES:
        row = join(model.association, session, q, day(24))
        assert (row["token"], row["sources"]) == (want, refs)
    assert join(model.association, session, CASES[0][0], day(32))["token"] is None


def test_mood_write_has_a_separate_answer_and_reversible_state(model):
    c = Conversation(model)
    row = c.step("我有点失落", day(0))
    assert row["signal"] == "sad" and row["recorded"] and row["source"] == 1
    before = c.calendar.state.weights.clone()
    edited, _ = c.correct(1, "listen")
    assert edited.calendar.state is None
    assert torch.equal(edited.rollback(1).calendar.state.weights, before)
    assert c.step(None, day(0))["source"] == 1
    recovered = c.step("昨天我感到怎么样？", day(1))
    assert "失落" in recovered["text"] and recovered["sources"] == [1]
    assert edited.step("昨天我感到怎么样？", day(1))["sources"] == []


def test_dialogue_tracks_two_distinct_sources_and_disallows_wrong_peer(model):
    c = Conversation(model)
    c.step("你好呀", day(0))
    assert c.step("我今天跟程雨一起去了海洋馆。", day(0))["recorded"]
    c.step("请扮演司夜。", day(0))
    assert c.step("今天中午我和程雨一起吃了冰粉。", day(0))["recorded"]
    stale = c.branch()
    assert c.step("我去海洋馆那天中午吃了什么？", day(24))["sources"] == [2, 4]
    assert c.step("我跟程语去海洋馆的那一天，中午吃的什么？", day(24))["sources"] == []
    for current in (c, stale):
        r = current.step("24天前中午我吃的是什么？", day(24))
        assert not r["sources"] and current.pending is not None
    r = c.step("那天我跟程雨一起的。", day(24))
    assert r["linked"] and r["sources"] == [4] and "冰粉" in r["text"]
    assert stale.pending is not None
    stale.step("换个话题吧", day(24))
    assert stale.pending is None
    assert stale.step("那天我跟程雨一起的。", day(24))["linked"] is False
