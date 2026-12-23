"""Real checkpoints, synthetic statements, no live session or profile."""

import pytest
import torch

from natlife.concept_train import ROOT
from natlife.neural_dialogue import restore
from natlife.occasion_dialogue import hear
from natlife.occasion_link import load
from natlife.occasion_model import WORDS, Reading
from natlife.occasion_state import dump
from natlife.occasion_state import load as reload_diary
from natlife.occasion_verify import NAME
from natlife.occasion_verify_audit import listen
from natlife.occasion_verify_fit import RESERVED, signature

DAY = 74722
EPISODE = "我昨晚跟阿雪在花鸟巷吃了豆腐汤。"
QUESTION = "我跟谁喝的汤？"
CHECK = "那天是晴天吗？"


@pytest.fixture(scope="module")
def bank():
    if not (ROOT / "adapters" / (NAME + ".pt")).is_file():
        pytest.skip("local optional verifier weights required")
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield load(verify=True)
    finally:
        torch.set_num_threads(count)


def record(bank, state=None, mode="record", weather=0, **fields):
    reading = Reading(mode, "none", -1, 0, weather, tuple(fields.get(k, "") for k in WORDS), 0.999, ())
    new, out = bank.step(state, None, DAY, state.turn + 1 if state else 1, parsed=reading)
    assert out.status == mode
    return new


def test_reserved_example_and_unknown_weather(bank):
    examples = {signature(s) for s in (EPISODE, QUESTION, CHECK)}
    assert examples == RESERVED
    assert not any(h.tobytes() in examples for h in restore(NAME)["hashes"].numpy())
    state, first = listen(bank, None, EPISODE)
    assert first and first.details["event"] == "record"
    row = state.rows[0]
    assert not row.get("weather")
    state, answer = listen(bank, state, QUESTION)
    assert answer.sources == (1,) and "阿雪" in answer.text
    assert ("food_family", (1,)) in answer.details["trace"]
    state, missing = listen(bank, state, CHECK)
    assert missing.details["field"] == "weather" and "不知道" in missing.text
    assert missing.details["verification"] == "unknown"
    assert not missing.sources and not missing.details["trace"]
    assert missing.details["episode"] == 1 and missing.details["episode_sources"] == (1,)
    assert missing.details["missing_reason"] == "field_not_recorded"
    assert missing.details["missing_field"] == "weather"
    assert state.focus.episode == 1
    for line, field, expected in (
        ("那个人是小梅吗？", "person", "阿雪"),
        ("我喝的不是排骨汤吧？", "food", "豆腐汤"),
        ("地点是白塔街吗？", "place", "花鸟巷"),
    ):
        state, out = listen(bank, state, line)
        assert out.details["field"] == field and out.details["verification"] == "different"
        assert expected in out.text and out.sources == (1,)
        assert (field, (1,)) in out.details["trace"]
        assert state.rows[0] is row and len(state.rows) == 1
        assert state.focus.episode == 1


@pytest.mark.parametrize("weather,expected,comparison", [(1, "下雨", "different"), (3, "晴天", "same")])
def test_same_question_changes_with_evidence(bank, weather, expected, comparison):
    state = record(bank, person="冬梅", place="雨花桥", food="红枣汤", weather=weather)
    row = state.rows[0]
    for line, negative in ((CHECK, False), ("那天不是晴天吗？", True), ("那天不是晴天。", True)):
        state, out = listen(bank, state, line)
        assert out.sources == (1,) and expected in out.text
        assert out.details["verification"] == comparison and out.details["negated"] == negative
        assert out.details["trace"] == (("weather", (1,)),)
        assert out.details["episode"] == 1 and out.details["episode_sources"] == (1,)
        assert not out.details["missing_reason"] and not out.details["missing_field"]
        assert state.rows[0] is row


def test_scope_and_wrong_candidate_never_become_search_shortcuts(bank):
    s = record(bank, person="陶欣", place="青石巷", food="排骨汤", weather=1)
    s = record(bank, s, person="夏雨", place="南街", food="鸡汤")
    original = s.rows
    s, ambiguous = listen(bank, s, QUESTION)
    assert not ambiguous.sources and ambiguous.details["event"] == "ambiguous"
    s, ambiguous = listen(bank, s, "跟我喝汤的是陶欣吗？")
    assert not ambiguous.sources and ambiguous.details["event"] == "ambiguous"
    s, out = listen(bank, s, "我在青石巷跟谁喝的汤？")
    assert "陶欣" in out.text and out.sources == (1,)
    assert {f for f, _ in out.details["trace"]} == {"person", "place", "food_family"}
    s, out = listen(bank, s, CHECK)
    assert out.sources == (1,) and "下雨" in out.text
    for line in (
        "我在南街跟谁喝的排骨汤？",
        "我跟谁喝的鲜虾汤？",
        "我跟谁喝的粥？",
        "我在哪里吃的汤圆？",
    ):
        s, out = listen(bank, s, line)
        assert not out.sources and out.details["event"] in ("missing", "unverified")
    assert s.rows is original


def test_retractions_copy_only_latest_witness_and_do_not_survive_reload_as_focus(bank):
    s = record(bank, person="苏杭", food="鱼汤", weather=1)
    s = record(bank, s, mode="amend", weather=3, person="周欣")
    s, reply = listen(bank, s, QUESTION)
    assert reply.sources == (1, 2) and "周欣" in reply.text and "苏杭" not in reply.text
    s, reply = listen(bank, s, CHECK)
    assert reply.sources == (2,) and reply.details["revised"] == (1,) and "晴天" in reply.text
    restored = reload_diary(bank, dump(bank, s), DAY, s.turn)
    assert restored.focus is None and not restored.previous
    _, absent = listen(bank, restored, CHECK)
    assert absent is None
    _, again = listen(bank, restored, QUESTION)
    assert again.sources == (1, 2) and "周欣" in again.text


def test_focus_expiry_interruption_and_no_active_memory(bank):
    s = record(bank, person="夏雨", place="青石巷", food="鸡汤", weather=1)
    assert listen(bank, s, CHECK, day=DAY + 1)[1] is None
    assert listen(bank, s, CHECK, turn=s.turn + 4)[1] is None
    assert listen(bank, None, CHECK)[1] is None
    stopped, ignored = hear(bank, s, CHECK, DAY, 2, available=False)
    assert ignored is None and not stopped.previous
    assert listen(bank, stopped, CHECK)[1] is None
    expired, out = listen(bank, s, QUESTION, day=DAY + 33)
    assert not expired.rows and out is None


@pytest.mark.parametrize(
    "line",
    (
        "你跟谁喝的汤？",
        "她跟谁喝了汤？",
        "明天我和谁喝汤？",
        "我跟谁煮的汤？",
        "谁跟我一起熬的汤？",
        "我不是在测试你。",
        "复述：那天是晴天吗？",
        "如果那天是晴天呢？",
        "你为什么觉得那天是晴天？",
        "我没说过那天是晴天。",
        "你是小雨吗？",
    ),
)
def test_non_episode_speech_does_not_trigger_or_change_the_event(bank, line):
    s = record(bank, person="李云", place="月桥", food="冬瓜汤")
    t, reply = listen(bank, s, line)
    assert reply is None
    assert t.rows is s.rows


def test_actual_question_cannot_write_a_meal(bank):
    s, _ = listen(bank, None, EPISODE)
    for line in ("我当时跟谁喝过汤？", "我昨晚跟谁喝的鱼汤？"):
        t, out = listen(bank, s, line)
        assert out and out.details["event"] in ("answer", "missing", "unverified")
        assert t.rows is s.rows and not t.previous


def test_common_companion_and_missing_field_are_distinct_from_no_episode(bank):
    s, source = listen(bank, None, "昨天和朋友吃了汤")
    assert source.details["event"] == "record" and source.sources == (1,)
    s, weather = listen(bank, s, CHECK)
    assert not weather.sources and not weather.details["trace"]
    assert weather.details["episode"] == 1 and weather.details["episode_sources"] == (1,)
    assert weather.details["missing_field"] == "weather"
    assert weather.details["missing_reason"] == "field_not_recorded"
    assert "不知道" in weather.text
    _, wrong = listen(bank, s, "我跟谁喝的鸡汤？")
    assert not wrong.sources and not wrong.details["episode_sources"]
    assert wrong.details["episode"] == 0 and not wrong.details["missing_field"]
    assert wrong.details["missing_reason"] == "no_matching_episode"


def test_explicit_missing_field_preserves_only_activated_row_and_current_witnesses(bank):
    s = record(bank, food="鱼汤", person="辛雨")
    s = record(bank, s, mode="append", place="小东门")
    s, missing = listen(bank, s, "喝汤那天是不是下雨？")
    assert missing.details["episode"] == 2 and missing.details["episode_sources"] == (1, 2)
    assert missing.details["missing_reason"] == "field_not_recorded"
    assert not missing.sources and not missing.details["trace"]
    s, peer = listen(bank, s, "那个人是小梅吗？")
    assert peer.sources == (1,) and "辛雨" in peer.text
    assert peer.details["episode"] == 2 and peer.details["episode_sources"] == (1, 2)


def test_unmatched_explicit_clue_does_not_restore_previous_episode(bank):
    s = record(bank, food="鱼汤", person="辛雨", place="青石桥")
    s, out = listen(bank, s, "在花鸟巷喝汤那次是晴天吗？")
    assert not out.sources and not out.details["episode_sources"]
    assert not out.details["episode"] and not s.focus.episode
    assert out.details["missing_reason"] == "no_matching_episode"
    _, next_answer = listen(bank, s, CHECK)
    assert next_answer is None


def test_other_activity_is_not_lost_and_two_events_stay_ambiguous(bank):
    s, first = listen(bank, None, "我晚上在青年宫排练合唱。")
    s, second = listen(bank, s, "我早上在青年宫学剪纸。")
    assert first.details["event"] == second.details["event"] == "record"
    assert len(s.rows) == 2
    _, out = listen(bank, s, "我去青年宫做什么来着？")
    assert out.details["field"] == "activity"
    assert out.details["event"] == "ambiguous" and not out.sources


def test_fronted_place_must_be_checked_even_when_candidate_matches(bank):
    s = record(bank, food="红豆粥", person="苏杭", place="树下")
    s = record(bank, s, food="鱼汤", person="苏杭", place="小桥")
    _, out = listen(bank, s, "在树下跟我喝汤的是苏杭吧？")
    assert out.details["event"] == "missing"
    assert not out.sources and not out.details["episode_sources"]
