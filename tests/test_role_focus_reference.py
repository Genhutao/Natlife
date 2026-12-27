"""Only the optional local checkpoint, never a web service or user profile."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from natlife.role_focus_scene import Parties, accept
from natlife.role_focus_scene_check import enter, respond, system
from natlife.role_focus_scene_eval import STORIES
from natlife.role_focus_visit import replay

NAME = "n1_role_focus_l"
PROMPT, FOLLOW = STORIES[0]
LAMP, QUESTIONS = STORIES[2]
CHEESE, PARTIES = STORIES[3]


@pytest.fixture(scope="module")
def net():
    needed = (
        NAME,
        "n1_sprout",
        "n1_referent_share",
        "n1_word_sharing_commit",
        "n1_word_sharing_context",
    )
    root = Path(__file__).resolve().parents[1] / "natlife" / "adapters"
    if not all((root / (item + ".pt")).exists() for item in needed):
        pytest.skip("optional local role and sharing checkpoints required")
    torch.set_num_threads(1)
    return system(NAME)


def test_four_scene_histories(net):
    result = replay(net)
    assert result["counts"] == {"turns": 16, "ok": 16, "stories": 4, "complete": 4}
    steps = result["stories"][0]["steps"]
    assert steps[2]["response"]["sources"] == (1, 2, 4)
    assert steps[3]["response"]["sources"] == (1, 5)


def test_requested_item_and_delivery_have_independent_evidence(net):
    result = replay(net, statuses=True)
    assert result["counts"] == {"turns": 7, "ok": 7, "stories": 3, "complete": 3}
    lamp, decline, offered = result["stories"]
    assert lamp["steps"][0]["response"]["report"]["angle"] == "which"
    assert lamp["steps"][1]["response"]["sources"] == (1, 3)
    assert decline["steps"][1]["response"]["sources"] == (1, 2, 3)
    assert offered["steps"][2]["response"]["sources"] == (1, 3, 4)
    c, _ = enter(net, PROMPT)
    respond(c, FOLLOW[0], 2.0)
    before = c.scene_focus
    counter = c.share_trace.rows[0].last
    result = respond(c, "你真的给过我东西了吗？", 3.0)
    assert result["report"]["angle"] == "prepared" and not result["report"]["performed"]
    assert c.witness is None and c.scene_focus is before and c.share_trace.rows[0].last == counter


def test_separate_visitors_and_sources(net):
    first, _ = enter(net, PROMPT)
    second, _ = enter(net, LAMP)
    assert second.share_trace is None
    assert first.scene_focus is not second.scene_focus
    assert not net.role_entry.propose_scene(first, FOLLOW[2], 90, 0, 1.8)
    respond(first, FOLLOW[0], 2.0)
    assert first.scene_focus.requested == 2
    assert second.scene_focus.requested == 0
    assert not net.role_entry.propose_scene(second, FOLLOW[2], 90, 0, 2.0)
    a = respond(first, QUESTIONS[0], 3.0)
    b = respond(second, QUESTIONS[0], 3.0)
    assert "早餐" in a["line"] and "灯笼" not in a["line"]
    assert "灯笼" in b["line"] and "早餐" not in b["line"]
    assert a["report"]["origin"] == b["report"]["origin"] == 1


@pytest.mark.parametrize(
    "mode", ("day", "time", "turn", "future", "exit", "switch", "recast", "corrected")
)
def test_revoke_scene(net, mode):
    c, _ = enter(net, LAMP)
    day, now = 90, 2.0
    if mode == "day":
        day += 1
    if mode == "time":
        now = 211.0
    if mode == "turn":
        c.turn = 10
    if mode == "future":
        now = 0.9
    if mode == "exit":
        c.active_role = "none"
    if mode == "switch":
        c.active_role = "knight"
    if mode == "recast":
        c.turn = 2
        c._origin = lambda _: 2
    if mode == "corrected":
        c.scene_focus = accept(net.role_entry, c, "", day, {"corrected": True}, now)
    assert not net.role_entry.propose_scene(c, QUESTIONS[0], day, 0, now)
    assert not accept(net.role_entry, c, "", day, {}, now)


def test_reentry_replaces_the_prop(net):
    c, _ = enter(net, PROMPT)
    respond(c, FOLLOW[0], 2.0)
    c.turn = 3
    c._origin = lambda _: 3
    out = {
        "style": "cat",
        "role": "cat",
        "stage": {"kind": "cat"},
        "ended": True,
        "outgoing": True,
        "text": "✓",
    }
    c.share_trace = net.role_entry.seed_sharing(c, LAMP, 90, out, 3.0, None)
    assert c.scene_focus.root == 3 and c.scene_focus.frame.object == "灯笼"
    assert c.scene_focus.requested == 0 and c.share_trace is None
    assert respond(c, QUESTIONS[0], 4.0)["sources"] == (3, 4)


def test_rejected_and_quoted_inputs_do_not_publish_parties(net):
    c, _ = enter(net, CHEESE)
    published = c.scene_focus
    proposal = net.role_entry.propose_scene(c, PARTIES[0], 90, 0, 2.0)
    assert proposal.witness == Parties("她", "你")
    assert c.scene_focus is published and not c.scene_focus.recipient
    c.witness = proposal.witness
    c.turn += 1
    out = {
        "style": "word_use",
        "role": "cat",
        "ended": True,
        "outgoing": True,
        "text": proposal.text,
        "operation": proposal.report(),
    }
    for rejected in (
        {"tick": True},
        {"outgoing": False},
        {"ended": False},
        {"text": ""},
        {"style": "verbatim"},
    ):
        assert accept(net.role_entry, c, PARTIES[0], 90, {**out, **rejected}, 2.0) is published
    for op in ({"actor_source": 4}, {"origin": 1}, {"performed": True}, {"move": "object"}):
        declined = {**out, "operation": {**proposal.report(), **op}}
        assert accept(net.role_entry, c, PARTIES[0], 90, declined, 2.0) is published
    c.scene_focus = accept(net.role_entry, c, PARTIES[0], 90, out, 2.0)
    assert c.scene_focus == replace(published, recipient="她", decliner="你", party_turn=2)
    c.tape = SimpleNamespace(mode=1)
    assert not net.role_entry.propose_scene(c, PARTIES[3], 90, 0, 3.0)
    c.tape = None
    for text in ("我只是转述，她想吃一点，我不要。", "请你复述“你捧的是什么”这句话。"):
        candidate = net.role_entry.propose_scene(c, text, 90, 0, 3.0)
        assert candidate is None
    assert c.scene_focus.recipient == "她" and c.scene_focus.decliner == "你"


@pytest.mark.parametrize("desired,rejected", (("小", "大"), ("大", "小")))
def test_amend_size_retains_the_request_origin(net, desired, rejected):
    c, _ = enter(net, PROMPT)
    respond(c, f"我可以吃一{rejected}口吗？", 2.0)
    value = respond(c, f"我要{desired}点的，不是那么{rejected}一块", 3.0)
    assert value["report"]["revision"] == "amount"
    assert value["report"]["amount"] == f"{desired}块"
    assert f"{desired}块早餐" in value["line"] and f"{rejected}块" not in value["line"]
    assert c.scene_focus.requested == 2 and c.scene_focus.quantity_turn == 3
    assert c.scene_focus.quantity == f"{desired}块"
    assert not value["report"]["performed"]
