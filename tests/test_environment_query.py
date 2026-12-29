import pytest

from natlife.environment_query_dialogue import propose


@pytest.mark.parametrize(
    "text,domain",
    [
        ("今天天气怎么样？", "weather"),
        ("外面气温多少度？", "weather"),
        ("明天会下雨吗？", "weather"),
        ("你那儿天气如何？", "weather"),
        ("现在冷不冷？", "weather"),
    ],
)
def test_live_environment_question_is_unknown_without_fabricating(text, domain):
    result = propose(text, 3, 2)
    assert result is not None and result.sources == (3,)
    assert result.details["event"] == "environment_query" and result.details["domain"] == domain
    assert result.details["observed"] is False and result.details["available"] is False
    assert result.details["answered"] is False and result.details["written"] is False
    assert "实时" in result.text and ("没有" in result.text or "无法" in result.text)


@pytest.mark.parametrize(
    "text",
    [
        "今天天气真好。",
        "今天下雨了，我很开心。",
        "天气是什么意思？",
        "把今天天气怎么样翻译成英语。",
        "他说今天会下雨。",
        "故事里的天气怎么样？",
        "现在的心情怎么样？",
        "你喜欢什么天气？",
    ],
)
def test_statements_meta_quotes_and_preferences_do_not_use_environment_fallback(text):
    assert propose(text, 1, 0) is None
from natlife.environment_query_dialogue import State, step


def test_user_weather_report_is_session_state_with_source():
    state, report = step(None, "今天下雨了。", 40, 1, 0)
    assert state == State(40, "今天", "下雨", 1, "今天下雨了。")
    assert report.details["event"] == "environment_report"
    assert report.details["reported"] is True and report.details["observed"] is False
    assert report.details["fact_status"] == "user_reported_unverified"
    assert report.details["written"] is False and report.sources == (1,)

    state, answer = step(state, "今天天气怎么样？", 40, 2, 1)
    assert state is not None and answer is not None
    assert answer.details["event"] == "environment_query" and answer.details["reported"] is True
    assert answer.details["answered"] is True and answer.details["observed"] is False
    assert answer.details["source"] == 1 and answer.sources == (1,)
    assert "第 1 轮" in answer.text and "下雨" in answer.text
    assert any(token in answer.text for token in ("传感器", "你的报告", "你提供的信息"))


def test_weather_report_does_not_answer_unspecified_temperature_or_tomorrow():
    state, _ = step(None, "今天下雨了。", 41, 1, 0)
    state, temp = step(state, "今天气温多少度？", 41, 2, 0)
    assert temp.details["answered"] is False and temp.details["available"] is False
    assert "没有说明" in temp.text and "下雨" in temp.text
    state, tomorrow = step(state, "明天会下雨吗？", 41, 3, 0)
    assert tomorrow.details["answered"] is False and tomorrow.details["available"] is False
    assert "实时天气" in tomorrow.text or "天气来源" in tomorrow.text


def test_good_weather_report_is_not_misread_as_user_anger():
    state, report = step(None, "今天天气真好。", 42, 7, 3)
    assert state is not None and state.condition == "天气好"
    assert report.details["event"] == "environment_report"
    assert "你报告" in report.text or "你说" in report.text
    assert "生气" not in report.text and "难过" not in report.text


def test_weather_state_expires_across_days_and_ignores_quotes():
    state, report = step(None, "今天下雨了。", 43, 1, 0)
    assert report is not None
    state, later = step(state, "今天天气怎么样？", 44, 2, 0)
    assert state is None and later.details["available"] is False
    state, quoted = step(None, "他说今天下雨了。", 43, 1, 0)
    assert state is None and quoted is None
