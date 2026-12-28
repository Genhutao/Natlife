"""Occurrence-date corrections move one event and remove its old date."""
from natlife.event_time_correction import parse


def test_mistaken_day_and_standard_reversal_bind_old_and_new_dates():
    first = parse("等等，我记混了，是上前天中午吃的，不是昨天。")
    assert first["old_day"] == "昨天" and first["new_day"] == "上前天"
    assert first["old_ago"] == 1 and first["new_ago"] == 3 and first["new_period"] == "中午"
    second = parse("不是昨天中午吃的，是前天中午吃的")
    assert (second["old_ago"], second["new_ago"], second["new_period"]) == (1, 2, "中午")
    third = parse("更正一下，是上前天中午去的，不是昨天")
    assert third["new_ago"] == 3 and third["new_period"] == "中午"


def test_questions_and_same_day_statements_do_not_move_records():
    for text in ("前天中午我吃了什么？", "不是昨天，是昨天。", "今天不是晴天。", "如果把昨天改成前天呢？"):
        assert parse(text) is None, text
