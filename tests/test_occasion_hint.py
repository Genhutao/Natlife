"""Tests run on trained weights, including a profile round-trip with no chat."""

from dataclasses import replace

import pytest
import torch

from natlife.occasion_dialogue import hear
from natlife.occasion_link import load as load_episodes
from natlife.occasion_model import Reading
from natlife.occasion_state import dump, load


@pytest.fixture(scope="module")
def bank():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    model = load_episodes()
    yield model
    torch.set_num_threads(before)


def listen(bank, state, line, *, day=74000):
    return hear(bank, state, line, day, 1 if not state else state.turn + 1)


def record(bank, state, **attrs):
    mode = attrs.pop("mode", "record")
    parsed = Reading(
        mode,
        "none",
        -1,
        0,
        0,
        tuple(attrs.get(k, "") for k in ("person", "place", "food", "activity", "feeling")),
        0.99,
        (),
    )
    day = 74000
    state, out = bank.step(state, None, day, 1 if not state else state.turn + 1, parsed=parsed)
    assert out.status == mode
    return state


@pytest.mark.parametrize(
    "initial,question,required,forbidden",
    [
        ("我在车站听了歌。", "我在哪里听的音乐？", "车站", "我在哪儿唱的歌？"),
        ("我在云端书店看了书。", "我在哪里读书？", "云端书店", "我在哪儿看电影？"),
        ("昨天我在安静街喝了拿铁。", "我在哪里喝的咖啡啊", "安静街", "我在哪里喝的美式？"),
        ("昨天我和春春在绿洲喝了咖啡。", "我去哪喝的咖啡？", "绿洲", "我在哪儿喝了奶茶？"),
        ("昨天我和小白在北街吃了香菇面。", "我是跟谁吃面的？", "小白", "我跟谁吃的牛肉面？"),
    ],
)
def test_free_wording_from_an_actual_ingestion(bank, initial, question, required, forbidden):
    state, admit = listen(bank, None, initial)
    assert admit and admit.details["event"] == "record"
    state, reply = listen(bank, state, question)
    assert required in reply.text and reply.sources == (1,)
    assert any(field.endswith("_family") for field, _ in reply.details["trace"])
    _, wrong = listen(bank, state, forbidden)
    assert wrong and not wrong.sources and required not in wrong.text


def test_category_cannot_change_the_type_of_an_equal_observed_span(bank):
    state, _ = listen(bank, None, "昨天我和晴晴在南门吃了油茶。")
    assert bank.decode(state.rows[-1].get("food")) == "油茶"
    assert state.rows[-1].get("activity") is None
    _, answer = listen(bank, state, "和晴晴在南门那回，我吃的什么？")
    assert "油茶" in answer.text and answer.sources == (1,)


def test_exact_coffee_and_unspecified_come_from_same_witness(bank):
    state, _ = listen(bank, None, "昨天我在安静街喝了拿铁。")
    _, out = listen(bank, state, "我在哪喝了拿铁？")
    assert "安静街" in out.text and out.sources == (1,)
    assert ("activity", (1,)) in out.details["trace"]


def test_direction_is_not_a_fact_or_a_target(bank):
    s = record(bank, None, person="天晴", food="荠菜面")
    s = record(bank, s, mode="append", place="山南")
    s, z = listen(bank, s, "我在哪儿吃的面？")
    assert z.sources == (1, 2) and "山南" in z.text
    assert ("food_family", (1,)) in z.details["trace"]
    assert ("place", (2,)) in z.details["trace"]
    assert bank.retrieve(s, s.focus, mode="walk", mask=("food_family",)).status != "answer"
    assert bank.retrieve(s, s.focus, mode="adaptive").value == "山南"
    assert not any(c.field.endswith("_family") for c in s.rows[0].cells)
    assert not s.habits
    count = s.count()
    blob = dump(bank, s)
    restored = load(bank, blob, s.day, s.turn)
    assert restored.count() == count
    assert restored.focus is None and restored.postings == s.postings
    for question in ("那天跟我吃面的是谁？", "我在哪里吃的面？"):
        _, answer = listen(bank, restored, question)
        assert answer and answer.details["event"] == "answer"
    latest, _ = listen(bank, restored, "我是跟谁吃面的？", day=74035)
    assert not latest.rows and not latest.postings


def test_multiple_hints_preserve_scope_and_require_support(bank):
    s = record(bank, None, person="阿华", place="后山", food="香菇面")
    s = record(bank, s, person="淼淼", place="门口", food="炒面")
    _, v = listen(bank, s, "我跟谁吃的面？")
    assert not v.sources and v.details["event"] == "ambiguous"
    t, v = listen(bank, s, "我和谁在门口吃的面？")
    assert v.sources == (2,) and "淼淼" in v.text
    assert ("food_family", (2,)) in v.details["trace"]
    assert bank.retrieve(t, t.focus, mode="walk", mask=("place",)).value == "淼淼"
    _, v = listen(bank, s, "我跟谁吃的面包？")
    assert not v.sources
    _, v = listen(bank, s, "我跟谁吃的泡面？")
    assert not v.sources
    mixed = record(bank, s, place="竹林", food="冬笋面")
    mixed = replace(mixed, rows=(mixed.rows[0], mixed.rows[-1]), postings=None)
    _, v = listen(bank, mixed, "我跟谁吃的面？")
    assert not v.sources


def test_correction_and_competing_participants(bank):
    s = record(bank, None, person="小苏", food="菠菜面")
    corrected = record(bank, s, mode="amend", food="胡萝卜粥")
    _, q = listen(bank, corrected, "我跟谁吃的面？")
    assert not q.sources
    _, q = listen(bank, corrected, "我跟谁吃的粥？")
    assert q.sources == (1, 2) and "小苏" in q.text
    for prompt in ("你跟谁吃的面？", "她和谁吃了面？", "我明天跟谁吃面？"):
        _, reply = listen(bank, s, prompt)
        assert reply is None
