"""Regression checks for cross-speaker desire binding and linked scene facts."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from natlife.role_focus import RoleFocus
from natlife.stage_food_span import Reader as FoodSpanReader
from natlife.stage_view import Linked, Party, propose as stage_propose
from natlife.stage_view_session import decide, enter, respond, system

ROOT = Path(__file__).resolve().parents[1] / "natlife" / "adapters"


@pytest.fixture(scope="module")
def net():
    needed = (
        "n1_role_focus_m",
        "n1_stage_view_g",
        "n1_food_span_c",
        "n1_sprout",
        "n1_referent_share",
        "n1_word_sharing_commit",
        "n1_word_sharing_context",
    )
    if not all((ROOT / (name + ".pt")).exists() for name in needed):
        pytest.skip("optional local role checkpoints required")
    torch.set_num_threads(1)
    rest = system("n1_stage_view_g", "n1_role_focus_m")
    rest.food_span = FoodSpanReader.load("n1_food_span_c")
    return rest


def test_role_food_head_recognizes_fried_dumplings():
    if not (ROOT / "n1_role_focus_m.pt").exists():
        pytest.skip("optional local role checkpoint required")
    role = RoleFocus.load("n1_role_focus_m")
    frame = role.focus_frame("你扮演一只守着锅贴的小猫。")
    assert frame is not None
    assert (frame.role, frame.object, frame.direction, frame.edible) == ("小猫", "锅贴", "actor", True)


@pytest.mark.parametrize(
    "text,quoted_word",
    (("她说他想吃一点。", "他"), ("他说她想吃。", "她"), ("她说她想吃一点。", "她")),
)
def test_reported_desire_binds_subject_not_reporter(net, text, quoted_word):
    c = enter(net, "你扮演一只守着锅贴的小猫。")
    out = respond(c, text, variant=0)
    assert out["operation"]["move"] == "wish"
    assert out["sources"] == [1, 2]
    assert quoted_word in out["text"]
    assert not out["operation"].get("performed")
    follow = respond(c, "到底是谁想吃？", variant=1)
    assert follow["operation"]["move"] == "want"
    assert quoted_word in follow["text"]


def test_compound_reported_want_and_request_remain_separate(net):
    c = enter(net, "你扮演一只守着锅贴的小猫。")
    out = respond(c, "她说他想吃锅贴但我只是替她要一口。", variant=0)
    report = out["operation"]
    assert report["move"] == "linked" and report["scene_only"] and not report["performed"]
    state = c.stage_view_state
    assert state is not None and len(state.facts) == 2
    assert {(x.kind, x.peer, x.amount) for x in state.facts} == {
        ("reported", "他", ""), ("addressed", "她", "一口")
    }
    assert isinstance(c.witness, Linked)
    assert all(isinstance(x, Party) and x.root == 1 for x in (c.witness.desire, c.witness.request))

    want = respond(c, "到底是谁想吃？", variant=1)
    assert want["operation"]["move"] == "want"
    assert "他" in want["text"] and "锅贴" in want["text"]

    asked = respond(c, "是谁替她要的？", variant=2)
    assert asked["operation"]["move"] == "by_you"
    assert "你" in asked["text"] and "她" in asked["text"]
    assert not asked["operation"].get("performed")


def test_refusal_keeps_a_negative_witness(net):
    c = enter(net, "你扮演一只守着锅贴的小猫。")
    out = respond(c, "他说他不想吃。", variant=0)
    assert out["operation"]["move"] == "decline"
    assert "他" in out["text"]
    follow = respond(c, "谁不想吃？", variant=1)
    assert follow["operation"]["move"] == "no_desire"
    assert "他" in follow["text"]


@pytest.mark.parametrize("text", ("转述一遍：她说她想吃异一点。", "如果她说她不想吃怎么办？"))
def test_quotes_and_hypotheticals_do_not_write_scene_facts(net, text):
    c = enter(net, "你扮演一只守着锅贴的小猫。")
    before = c.stage_view_state
    assert decide(c, text, now=2.0, variant=0) is None
    assert c.stage_view_state == before


def test_plain_cat_role_learns_prop_from_compound(net):
    c = enter(net, "请扮演一只小猫。")
    assert c.stage_view_state is not None and c.stage_view_state.prop == ""
    assert c.stage_view_state.edible
    out = respond(c, "她说他想吃锅贴，但我只是替她要一口。", variant=0)
    assert out["operation"]["move"] == "linked"
    assert c.stage_view_state.prop == "锅贴"
    assert {(p.kind, p.peer, p.object) for p in c.stage_view_state.facts} == {
        ("reported", "他", "锅贴"), ("addressed", "她", "锅贴")
    }
    want = respond(c, "到底是谁想吃？", variant=1)
    assert want["operation"]["move"] == "want" and "他" in want["text"] and "锅贴" in want["text"]

@pytest.mark.parametrize(
    "text,word",
    (
        ("同学说过弟弟想吃芝士", "芝士"),
        ("阿澈刚说小葵想吃三明治", "三明治"),
        ("我替她留了一份鱼丸", "鱼丸"),
        ("朋友表示姐姐不想尝虾滑", "虾滑"),
    ),
)
def test_wider_food_reader_locates_unseen_food_words(text, word):
    reader = FoodSpanReader.load("n1_food_span_c")
    found = reader.scan(text)
    assert found is not None and found.text == word and found.start >= 1


def test_exit_role_can_quote_the_previous_role_utterance():
    prior = "喵～我在呢。今天怎么样？"
    memory = NS(root=1, live=lambda c, day, now: True)
    c = NS(
        system=NS(stage_view=object()), stage_view_state=memory, turn=2,
        active_role="cat", tape=NS(mode=0, answer=tuple(map(ord, prior))),
        live_flow=NS(sends=0), floor_action="pass",
    )
    proposal = stage_propose(c, "退出角色。刚才那只猫说了什么？", 20, 0, 15.0)
    assert proposal is not None
    assert proposal.details["release"] is True and proposal.details["role_recall"] is True
    assert prior in proposal.text and proposal.sources == (2, 3)
