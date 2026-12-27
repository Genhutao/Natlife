"""Use the real local word-sharing pointer and voice without starting the application."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from natlife.role_focus_eval import PAIRS
from natlife.role_focus_frame_eval import QUERIES
from natlife.role_focus_scene_check import enter, respond, system

PROMPT = PAIRS[0][0][0]
NAME = "n1_role_focus_l"


@pytest.fixture(scope="module")
def net():
    root = Path(__file__).resolve().parents[1] / "natlife" / "adapters"
    needed = (
        NAME,
        "n1_sprout",
        "n1_referent_share",
        "n1_word_sharing_commit",
        "n1_word_sharing_context",
    )
    if any(not (root / (key + ".pt")).exists() for key in needed):
        pytest.skip("optional role and word-sharing weights not installed")
    torch.set_num_threads(1)
    return system(NAME)


def test_bind_action_and_object_without_claiming_ownership(net):
    frame = net.role_entry.focus_frame(PROMPT)
    assert (frame.kind, frame.role, frame.action, frame.object) == ("cat", "猫", "守着", "早餐")
    assert frame.edible and frame.direction == "actor"
    c, witness = enter(net, PROMPT)
    assert witness.recall(net, 1, 1.1) == "早餐"
    (row,) = c.share_trace.rows
    assert not row.fact.owner and (row.fact.agent, row.fact.action) == ("猫", "守着")
    assert row.phase == "mentioned" and row.sources == (1,)
    assert row.fact.item == "早餐" and not row.fact.count
    reverse = net.role_entry.focus_frame(PAIRS[0][1][0])
    assert (reverse.role, reverse.object, reverse.direction) == ("早餐", "猫", "dependent")
    assert not reverse.edible


@pytest.mark.parametrize(
    "flags",
    [
        {"tick": True},
        {"corrected": True},
        {"ended": False},
        {"outgoing": False},
        {"text": ""},
        {"role": "knight"},
        {"stage": {"kind": "named"}},
    ],
)
def test_never_publish_speculative_role(net, flags):
    c, witness = enter(net, PROMPT, **flags)
    assert c.share_trace is None and witness is None


@pytest.mark.parametrize(
    "text",
    [
        "一起演一小段，你是只看着画册的橘猫。",
        "戏里你演叼着家门钥匙的猫咪。",
        "这次来演一只趴在饼干旁边的猫。",
        "你来演一只被饼干砸到的猫。",
        "请你演一只拿着餐巾纸的猫。",
        "麻烦你给窗台上的猫梳毛。",
        "我来演一只抱着奶瓶的小猫。",
    ],
)
def test_no_food_write_from_an_unrelated_argument(net, text):
    c, witness = enter(net, text)
    assert c.share_trace is None and witness is None


def test_expired_revoked_wrong_speaker_or_spent_scene(net):
    c, _ = enter(net, PROMPT)
    rows = c.share_trace.rows
    read = net.role_entry.continued_request
    assert read(c, "我可以吃一小口吗？", 91, 0, 2.0, rows) is None
    assert read(c, "我可以吃一小口吗？", 90, 0, 220.0, rows) is None
    c.active_role = "none"
    assert read(c, "我可以吃一小口吗？", 90, 0, 2.0, rows) is None
    c.active_role = "cat"
    c._origin = lambda track: 3
    assert read(c, "我可以吃一小口吗？", 90, 0, 2.0, rows) is None
    c._origin = lambda track: 1
    for row in (
        replace(rows[0], active=False),
        replace(rows[0], sources=(1, 2)),
        replace(rows[0], phase="declined"),
        replace(rows[0], phase="taken"),
    ):
        c.share_trace = replace(c.share_trace, rows=(row,))
        assert read(c, "我可以吃一小口吗？", 90, 0, 2.0, (row,)) is None


def test_negative_controls_do_not_trigger_continuations(net):
    c, _ = enter(net, PROMPT)
    for text, phase, expected in QUERIES:
        if expected != "none":
            continue
        row = replace(c.share_trace.rows[0], phase=phase)
        c.share_trace = replace(c.share_trace, rows=(row,))
        assert not net.role_entry.continued_request(c, text, 90, 0, 2.0, (row,)), text


@pytest.mark.parametrize("scale", ("小", "大"))
def test_measure_changes_but_scene_origin_is_stable(net, scale):
    c, _ = enter(net, PROMPT)
    first = respond(c, f"我可以吃一{scale}口吗？", 2.0, 1)
    assert first["report"]["owner"] == "guest"
    assert first["sources"] == (1, 2)
    assert first["report"]["scene_only"] and not first["report"]["performed"]
    assert first["report"]["amount"] == f"一{scale}口"
    assert f"一{scale}口早餐" in first["line"] and "一半" not in first["line"]
    amended = respond(c, f"我没有要抢，{scale}块就好", 3.0, 2)
    assert amended["sources"] == (1, 2, 3)
    assert amended["report"]["prior"] == "offered"
    assert amended["report"]["revision"] == "amount"
    assert amended["report"]["amount"] == f"{scale}块"
    assert amended["report"]["angle"] == "offer"
    assert f"{scale}块早餐" in amended["line"] and "一半" not in amended["line"]
    assert c.share_trace.rows[0].fact.item == "早餐"
    assert c.witness.recall(net, c.turn, 3.1) == "早餐"
