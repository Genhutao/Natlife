"""Nested belief reports preserve viewpoint and do not force an ambiguous pronoun."""
from natlife.nested_pronoun import step


def test_nested_belief_keeps_viewpoint_separate_from_fact():
    sentence = "小明说小红觉得小刚会迟到，他自己却没迟到。谁可能迟到？"
    state, reading = step(None, sentence, 1, 0)
    assert state is not None and reading is not None
    assert reading.details["event"] == "nested_pronoun"
    assert reading.details["outer"] == "小明"
    assert reading.details["believer"] == "小红"
    assert reading.details["target"] == "小刚"
    assert reading.details["candidates"] == ["小明", "小刚"]
    assert reading.details["fact_status"] == "believed_not_observed"
    assert "小刚" in reading.text and "看法" in reading.text
    assert "已确认事实" in reading.text or "现实结论" in reading.text or "不能替事实" in reading.text


def test_followup_reports_both_candidates_instead_of_guessing():
    sentence = "小明说小红觉得小刚会迟到，他自己却没迟到。谁可能迟到？"
    state, _ = step(None, sentence, 1, 0)
    state, reading = step(state, "“他自己”可能指谁？", 2, 1)
    assert state is None and reading is not None
    assert reading.details["action"] == "resolve_reference"
    assert reading.details["ambiguity"] is True and reading.details["resolved"] is False
    assert reading.details["candidates"] == ["小明", "小刚"]
    assert "小明" in reading.text and "小刚" in reading.text
    assert reading.sources == (1,)


def test_same_name_and_expired_followup_are_rejected():
    state, reading = step(None, "小明说小明觉得小刚会迟到，他自己却没迟到。谁可能迟到？", 1, 0)
    assert state is None and reading is None
    state, _ = step(None, "小明说小红觉得小刚会迟到，他自己却没迟到。谁可能迟到？", 1, 0)
    state, reading = step(state, "他自己指谁？", 8, 0)
    assert state is None and reading is None
