"""CPU-only, no browser or profile access. Trained checks need the optional checkpoint."""

from datetime import date
from pathlib import Path
from random import Random

import pytest
import torch

from natlife.role_focus import SLOTS, RoleFocus, addresses, operands
from natlife.role_focus_data import compose, example
from natlife.role_focus_eval import PAIRS, STORIES, regression


def test_position_supervision_and_disconnected_spans():
    row = compose("stage", ["演", ("role", "猫"), "抱着", ("object", "猫")], "cat")
    assert row.labels == (0, 1, 0, 0, 2)
    scores = torch.nn.functional.one_hot(torch.tensor(row.labels), len(SLOTS) + 1)
    assert operands(row.text, scores) == {"role": "猫", "object": "猫"}
    scores[-1] = scores[1]
    assert operands(row.text, scores) == {}
    rng = Random(9041)
    for _ in range(1200):
        row = example(rng)
        assert len(row.labels) == len(row.text)
        if row.intent == "stage":
            labels = torch.nn.functional.one_hot(torch.tensor(row.labels), len(SLOTS) + 1)
            copied = operands(row.text, labels)
            assert copied.get("role") and copied["role"] in row.text
            assert all(copied.get(SLOTS[i - 1]) for i in set(row.labels) if i)


@pytest.fixture(scope="module")
def model():
    name = "n1_role_focus_l"
    path = Path(__file__).resolve().parents[1] / "natlife" / "adapters" / (name + ".pt")
    if not path.exists():
        pytest.skip("optional N1 role focus checkpoint not installed")
    torch.set_num_threads(1)
    return RoleFocus.load(name)


def test_address_evidence_beats_overlapping_fields():
    logits = torch.full((8, 2 * len(SLOTS)), -9.0)
    logits[0] = 0.0
    logits[2, 0] = logits[3, 1] = 10.0
    logits[3, 2] = logits[7, 3] = 7.0
    logits[5, 4] = logits[7, 5] = 8.0
    fields, actor = addresses("演小猫在图书馆", logits, torch.zeros(7, len(SLOTS) + 1))
    assert fields == {"role": "小猫", "place": "图书馆"}
    assert actor.tolist() == [[False, True, True, False, False, False, False]]


def test_start_and_reversal(model):
    for text, expected, role, prop in PAIRS[0]:
        entry, fields = model.parse(text)
        assert (entry.kind, fields.get("role"), fields.get("object")) == (expected, role, prop)
        assert "alias" not in fields
    entry, scene = model.scene(PAIRS[0][0][0], None, 1, 1, 0)
    assert entry.kind == "cat" and scene is None
    entry, scene = model.scene(PAIRS[0][1][0], None, 1, 1, 0)
    assert entry.kind == "block" and scene.state.actor.role == "早餐"
    assert scene.state.actor.alias == ""


def test_alias_protection_and_requests(model):
    for text in ("以后请叫我米团。", "你以后就叫小杏啦。", "你演顾星遥吧"):
        assert model.parse(text)[0].kind == "pass"
    for text in ("请你把早餐端给猫。", "麻烦你给窗台上的猫梳毛。", "请不要演这个医生"):
        entry, direction = model.scene(text, None, 1, 1, 0)
        assert entry.kind in ("block", "pass") and direction is None
    assert model.scene("别演了", None, 1, 2, 0, "cat")[0].kind == "exit"
    assert model.scene("不要退出角色扮演", None, 1, 2, 0, "cat")[0].kind == "stay"


def test_multi_turn_scene(model):
    for story in STORIES:
        state = None
        for turn, (text, event, actor, peer) in enumerate(story, 1):
            _, direction = model.scene(text, state, 11, turn, 0)
            assert direction and direction.event == event
            state = direction.state
            assert (state.actor.role if state else "") == actor
            assert (state.peer.role if state and state.peer else "") == peer
        assert state is None


@torch.inference_mode()
def test_role_binding_then_exit(model):
    from natlife.ensemble_cast import interpret
    from natlife.theatre_model import Theatre
    from natlife.viewpoint import PointOfView

    root = Path(__file__).resolve().parents[1] / "natlife" / "adapters"
    needed = (
        "n1_recipient",
        "n1_discourse",
        "n1_discourse_dual",
        "n1_actor",
        "n1_shared_memory",
        "n1_narrative",
    )
    if any(not (root / (component + ".pt")).exists() for component in needed):
        pytest.skip("optional isolated theatre weights missing")
    theatre = Theatre.load("n1_recipient")
    theatre.perspective = PointOfView.load("n1_discourse_dual")
    day = date(2026, 12, 27)
    role, prior, third = "none", None, None
    for turn, (text, expected) in enumerate(
        (
            (PAIRS[0][0][0], "cat"),
            ("先别结束扮演", "role_keep"),
            ("别演了", "role_exit"),
            ("请你扮演一位骑士", "knight"),
            ("不演了", "role_exit"),
        ),
        1,
    ):
        entry, direction = model.scene(text, None, day.toordinal(), turn, 0, role)
        assert direction is None
        view = interpret(theatre, text, role, prior, third, day, turn)
        updated = model.revise(entry, view, theatre, role, prior, third, day, turn)
        assert updated.proposal.signal == expected
        assert updated.name is None and not updated.reading.entity.any()
        prior, third = updated.proposal.updated, updated.other
        if expected in ("cat", "knight"):
            role = expected
        if expected == "role_exit":
            role = "none"
    assert role == "none"


def test_role_description_regression(model):
    result = regression(model)
    assert not result["errors"]
    c = result["counts"]
    assert c["new_legacy"] == c["legacy"]
    assert c["new_protected"] == c["protected"]
    assert c["new_bound"] == c["turns"]
    assert c["transfer_new_bound"] == c["transfer_turns"]
