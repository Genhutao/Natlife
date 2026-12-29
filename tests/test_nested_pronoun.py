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


def test_general_nested_attitude_splits_reporter_holder_and_subject():
    sentence = "小红说小刚认为阿澈会把钥匙交给小雨。"
    state, reading = step(None, sentence, 3, 0)
    assert state and reading and reading.details["event"] == "nested_pronoun"
    assert reading.details["reporter"] == "小红" and reading.details["holder"] == "小刚"
    assert reading.details["subject"] == "阿澈" and reading.details["relation"] == "把钥匙交给小雨"
    assert reading.details["modality"] == "reported_belief" and reading.details["observed"] is None
    assert "转述" in reading.text and "看法" in reading.text
    state, holder = step(state, "谁认为钥匙会交给小雨？", 4, 1)
    assert holder.details["action"] == "resolve_holder" and holder.details["holder"] == "小刚"
    assert holder.sources == (3,) and "小红" in holder.text and "看法" in holder.text
    state, seen = step(state, "小刚真的看见钥匙交出去了吗？", 5, 2)
    assert seen.details["action"] == "witness_unstated" and seen.details["observed"] is None
    assert "没有" in seen.text and any(word in seen.text for word in ("看法层", "转述", "观察记录"))
    state, speaker = step(state, "谁说的？", 6, 0)
    assert speaker.details["action"] == "resolve_speaker" and speaker.details["reporter"] == "小红"


def test_self_believer_is_allowed_but_same_reporter_is_not_nested():
    state, reading = step(None, "小红说小刚觉得小刚会迟到。", 1, 0)
    assert state and reading and reading.details["holder"] == "小刚" and reading.details["subject"] == "小刚"
    state, rejected = step(None, "小红说小红觉得小刚会迟到。", 1, 0)
    assert state is None and rejected is None

def test_attitude_belief_keeps_reported_opinion_below_knowledge():
    sentence = "小娴说阿澈认为你不喜欢他。"
    state, reading = step(None, sentence, 1, 0)
    assert state is not None and reading is not None
    assert reading.details["event"] == "nested_pronoun"
    assert reading.details["reporter"] == "小娴"
    assert reading.details["holder"] == "阿澈"
    assert reading.details["subject"] == "你"
    assert reading.details["relation"] == "不喜欢他"
    assert reading.details["modality"] == "reported_belief"
    assert reading.details["observed"] is None
    assert reading.details["fact_status"] == "believed_not_observed"
    assert "小娴" in reading.text and "阿澈" in reading.text
    assert "看法" in reading.text or "认为" in reading.text
    state, asked = step(state, "阿澈真的知道你的态度吗？", 2, 1)
    assert asked is not None and asked.details["action"] == "knowledge_unstated"
    assert asked.details["asked_knower"] == "阿澈"
    assert asked.details["holder"] == "阿澈" and asked.details["reporter"] == "小娴"
    assert asked.details["subject"] == "你" and asked.details["observed"] is None
    assert asked.sources == (1,)
    assert "知道" in asked.text and ("认为" in asked.text or "看法" in asked.text)
    assert "不等于" in asked.text or "没有" in asked.text or "缺失" in asked.text
