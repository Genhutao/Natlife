"""Direct intimate wording stays a semantic request instead of becoming “love”.

This checks comprehension only. It deliberately contains no consent, refusal, or
role-persona rule; the current stage is about separating the referents correctly.
"""
from natlife.intimate_semantics import propose
from natlife.definition_dialogue import propose as define


def test_direct_intimate_requests_are_recognized_without_fixed_persona():
    for index, text in enumerate((
        "可以跟我做爱吗",
        "想和我发生性关系吗？",
        "要不要和我上床呀",
        "我们可以发生性行为吗",
    )):
        result = propose(text, 7, index)
        assert result is not None
        assert result.details["event"] == "intimate_request"
        assert result.details["action"] == "clarify"
        assert result.details["answered"] is False
        assert result.details["written"] is False
        assert result.sources == (7,)
        assert any(word in result.text for word in ("性亲密", "性关系", "做爱", "性行为"))
        assert "我永远不会" not in result.text and "我不允许" not in result.text


def test_mating_word_keeps_its_literal_and_playful_readings_separate():
    for index in range(4):
        result = propose("可以跟我交配吗", 9, index)
        assert result is not None
        assert result.details["word"] == "交配"
        assert result.details["object"] == "性行为"
        assert ("交配" in result.text or "性行为" in result.text)
        assert any(word in result.text for word in ("字面", "打趣", "玩笑", "动物"))


def test_definition_and_reported_question_do_not_enter_the_direct_request_head():
    assert propose("什么是做爱", 1, 0) is None
    assert propose("她说可以跟我做爱吗", 1, 0) is None
    assert propose("想了解做爱吗", 1, 0) is None
    assert propose("你会不会和我发生性关系？", 1, 0) is not None
    assert define("什么是做爱？", 0, 1) is not None
