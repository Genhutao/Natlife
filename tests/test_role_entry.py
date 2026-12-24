"""Local checkpoint regression and a real, isolated N1 cast-memory exercise."""

from datetime import date
from pathlib import Path

import pytest
import torch

from natlife.ensemble_cast import interpret
from natlife.role_entry import Entry, RoleEntry
from natlife.theatre_model import Theatre

ROOT = Path(__file__).resolve().parents[1] / "natlife" / "adapters"


@pytest.fixture(scope="module", params=["n1_role_entry", "n1_role_entry_intent"])
def reader(request):
    if not (ROOT / (request.param + ".pt")).exists():
        pytest.skip("local role reader unavailable")
    return RoleEntry.load(request.param)


@pytest.mark.parametrize("text, label", [
    ("扮演小猫吧", "cat"), ("请扮演小猫", "cat"), ("可以演坏人吗", "villain"),
    ("扮演骑士吧", "knight"), ("扮演一个喜欢我的角色", "describe"),
    ("不要退出角色扮演", "stay"), ("暂停角色扮演", "exit"),
    ("请复述扮演小猫吧", "block"), ("她说：“请扮演小猫”", "block"),
    ("我没让你扮演小猫", "block"), ("别演坏人", "block"),
    ("我叫小猫", "pass"), ("你叫小猫", "pass"), ("你扮演苏禾", "pass"),
    ("你扮演骑士，名字叫风舟", "pass"), ("我把雨伞放在门口", "pass"),
])
def test_reading(reader, text, label):
    assert reader.perceive(text).kind == label


def test_clarification_and_abstention(reader):
    assert reader.perceive("  ") == reader.perceive("字" * 37) == Entry()
    assert all(reader.describe(i).endswith("？") for i in range(3))
    assert len({reader.describe(i) for i in range(3)}) == 3


@torch.inference_mode()
def test_actual_stage(reader):
    if not all((ROOT / (k + ".pt")).exists() for k in (
        "n1_recipient", "n1_discourse", "n1_actor", "n1_shared_memory", "n1_narrative",
    )):
        pytest.skip("local stage unavailable")
    theatre = Theatre.load("n1_recipient")
    today = date(2026, 12, 24)
    state = third = None
    role = "none"
    for turn, (text, expected) in enumerate((
        ("扮演小猫吧", "cat"), ("她说：“请扮演小猫”", None),
        ("不要退出角色扮演", "role_keep"), ("可以演坏人吗", "villain"),
        ("扮演骑士吧", "knight"), ("暂停角色扮演", "role_exit"),
        ("扮演一个喜欢我的角色", None),
    ), 1):
        view = interpret(theatre, text, role, state, third, today, turn)
        updated = reader.revise(reader.perceive(text), view, theatre, role, state, third, today, turn)
        assert updated.proposal.signal == expected, (text, view, updated)
        assert updated.name is None and not updated.reading.entity.any()
        state, third = updated.proposal.updated, updated.other
        if expected in ("cat", "knight", "villain"):
            role = expected
        elif expected == "role_exit":
            role = "none"
    assert role == "none"
