"""Named-party inquiry checks: a request is not the requested person's own desire."""
from pathlib import Path

import pytest
import torch

from natlife.stage_food_span import Reader as FoodSpanReader
from natlife.stage_view import StageFacts
from natlife.stage_view_model import Reader
from natlife.stage_view_session import decide, enter, respond, system

ROOT = Path(__file__).resolve().parents[1] / "natlife" / "adapters"


@pytest.fixture(scope="module")
def net():
    needed = (
        "n1_stage_view_u", "n1_role_focus_m", "n1_sprout",
        "n1_referent_share", "n1_word_sharing_commit", "n1_word_sharing_context",
    )
    if not all((ROOT / (name + ".pt")).exists() for name in needed):
        pytest.skip("optional local role checkpoints required")
    torch.set_num_threads(1)
    return system("n1_stage_view_u", "n1_role_focus_m")


@pytest.fixture
def linked(net):
    c = enter(net, "请扮演一只抱着锅贴的小猫。")
    out = respond(c, "她说他想吃锅贴，但我只是替她要一口。", variant=0)
    assert out["operation"]["move"] == "linked"
    return c


def test_concrete_party_followup_does_not_substitute_other_person(linked):
    out = respond(linked, "她本人想吃吗？", variant=1)
    assert out["operation"]["move"] == "unknown_want"
    assert "她" in out["text"] and "锅贴" in out["text"]
    assert "想吃锅贴的是他" not in out["text"]
    assert not out["operation"].get("performed")


def test_reported_party_can_be_checked_separately(linked):
    out = respond(linked, "他想吃吗？", variant=1)
    assert out["operation"]["move"] == "want"
    assert "他" in out["text"] and "锅贴" in out["text"]


def test_unknown_third_party_is_not_given_someone_elses_desire(linked):
    out = respond(linked, "小娴本人想吃吗？", variant=1)
    assert out["operation"]["move"] == "not_reported"
    assert "小娴" in out["text"] and ("没听到" in out["text"] or "没有依据" in out["text"])
    assert "想吃锅贴的是小娴" not in out["text"]


def test_generic_who_question_still_finds_reported_desire(linked):
    out = respond(linked, "到底是谁想吃？", variant=1)
    assert out["operation"]["move"] == "want" and "他" in out["text"]


def test_addressed_party_self_preference_remains_unknown(net):
    c = enter(net, "请扮演一只抱着锅贴的小猫。")
    out = respond(c, "给她留一口锅贴。", variant=0)
    assert out["operation"]["move"] == "reserve"
    own = respond(c, "她自己想吃吗？", variant=1)
    assert own["operation"]["move"] == "unknown_want"
    assert "她" in own["text"] and ("不知道" in own["text"] or "没在这里说" in own["text"])
    other = respond(c, "他自己想吃吗？", variant=2)
    assert other["operation"]["move"] == "not_addressed"
    assert "她" in other["text"] and "他" in other["text"] and ("没听到" in other["text"] or "不清楚" in other["text"])


@pytest.mark.parametrize(
    "text,peer",
    (
        ("她本人想吃吗？", "她"), ("他自己想吃吗？", "他"),
        ("阿澈本人想吃锅贴吗？", "阿澈"), ("那个人自己想吃吗？", "那个人"),
    ),
)
def test_query_reader_learns_short_party_spans(text, peer):
    reader = Reader.load("n1_stage_view_u")
    reading = reader.encoder.scan(text, ("playing", "reported", True))
    assert reading.intent == "whose_desire" and reading.peer == peer

def test_one_utterance_can_bind_three_distinct_scene_facts(net):
    c = enter(net, "请扮演一只抱着锅贴的小猫。")
    out = respond(c, "她说他想吃锅贴，我替她要一口，也替阿澈留一点锅贴。", variant=0)
    assert out["operation"]["move"] == "linked"
    assert isinstance(c.witness, StageFacts)
    assert [(x.kind, x.peer, x.amount) for x in c.witness.items] == [
        ("reported", "他", ""), ("addressed", "她", "一口"), ("addressed", "阿澈", "一点")
    ]
    assert not out["operation"].get("performed")
    for query, move, names in (
        ("她本人想吃吗？", "unknown_want", ("她",)),
        ("阿澈本人想吃吗？", "unknown_want", ("阿澈",)),
        ("到底是谁想吃？", "want", ("他",)),
    ):
        reply = respond(c, query, variant=c.turn)
        assert reply["operation"]["move"] == move
        assert all(name in reply["text"] for name in names)


def test_later_refusal_in_the_same_scene_rebinds_the_reported_party(net):
    c = enter(net, "请扮演一只抱着锅贴的小猫。")
    out = respond(c, "她说他想吃锅贴，我替她要一口，他不想吃。", variant=0)
    assert out["operation"]["move"] == "linked"
    assert [x.kind for x in c.witness.items] == ["reported", "addressed", "refused"]
    reply = respond(c, "他想吃吗？", variant=c.turn)
    assert reply["operation"]["move"] == "no_desire" and "他" in reply["text"]

def test_plain_cat_can_enter_scene_with_unseen_food_word(net):
    worker = system("n1_stage_view_u", "n1_role_focus_m")
    worker.food_span = FoodSpanReader.load("n1_food_span_c")
    c = enter(worker, "请扮演一只小猫。")
    out = respond(c, "她说他想吃三明治，但我只是替她要一口。", variant=0)
    assert out["operation"]["move"] == "linked"
    assert c.stage_view_state.prop == "三明治"
    assert not out["operation"].get("performed")
    follow = respond(c, "到底是谁想吃？", variant=c.turn)
    assert follow["operation"]["move"] == "want" and "三明治" in follow["text"]

@pytest.mark.parametrize(
    "text",
    ("转述一遍：她说她想吃三明治。", "如果她说她想吃芝士怎么办？", "她说披萨在车里。"),
)
def test_new_food_forms_do_not_turn_quotes_or_hypotheticals_into_facts(net, text):
    worker = system("n1_stage_view_u", "n1_role_focus_m")
    worker.food_span = FoodSpanReader.load("n1_food_span_c")
    c = enter(worker, "请扮演一只小猫。")
    before = c.stage_view_state
    assert decide(c, text, now=2.0, variant=0) is None
    assert c.stage_view_state == before
