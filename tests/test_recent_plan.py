"""Explicit near-future plans support omission queries and cancellation."""
from natlife.recent_plan import step


def test_split_meal_statement_recalls_the_planned_meal_from_its_source():
    state, reading = step(None, "我今天中午吃了牛肉面，晚上打算喝粥。", 100, 1, 0)
    assert reading is None
    assert [(row.slot, row.mode, row.body) for row in state.rows] == [("晚上", "打算", "喝粥")]
    state, reading = step(state, "晚饭呢？", 100, 2, 0)
    assert reading is not None and reading.details["event"] == "recent_plan"
    assert reading.sources == (1,)
    assert "晚上" in reading.text and "打算喝粥" in reading.text
    assert reading.details["provisional"] is True


def test_explicit_plan_question_and_other_slots_stay_distinct():
    state, _ = step(None, "今晚准备喝粥，明天打算去公园。", 100, 3, 0)
    state, reading = step(state, "我晚上准备喝什么？", 100, 4, 1)
    assert reading and reading.details["slot"] == "晚上" and "喝粥" in reading.text
    state, reading = step(state, "明天呢？", 100, 5, 2)
    assert reading and reading.details["slot"] == "明天" and "去公园" in reading.text


def test_cancel_and_day_expiry_remove_the_plan():
    state, _ = step(None, "晚上打算喝粥。", 100, 1, 0)
    state, reading = step(state, "晚上不打算喝粥了。", 100, 2, 0)
    assert reading is None and state.rows == ()
    state, _ = step(None, "今晚打算喝粥。", 100, 1, 0)
    state, reading = step(state, "晚饭呢？", 103, 2, 0)
    assert reading is None and state.rows == ()


def test_reported_or_question_plan_does_not_enter_memory():
    state, _ = step(None, "小明说明天打算去公园。", 100, 1, 0)
    assert state.rows == ()
    state, _ = step(None, "你打算去哪？", 100, 1, 0)
    assert state.rows == ()
