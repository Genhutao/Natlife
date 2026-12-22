import pytest

from natlife.reading_replay import check_split, evaluate, group, inputs, norm, summary


def sample():
    meta = dict(scene="a", family="walk", source="story")
    x = dict(role="user", content="红盒子。\n她到了。\n拿什么？")
    a = dict(role="assistant", content="盒子")
    return [
        dict(messages=[x], target="盒子", meta=meta),
        dict(
            messages=[x, a, dict(role="user", content="什么颜色？")],
            target="红",
            meta={**meta, "multi": True},
        ),
    ]


def test_no_teacher_text_and_control_keeps_question():
    dialogs = list(group(sample()[::-1]))
    seen = []

    def respond(inputs):
        seen.append(inputs)
        return ["错误" if len(x) == 1 else "红。" for x in inputs]

    logs = []
    results = evaluate(dialogs, respond, logs.append)
    assert seen[1][0][1] == seen[3][0][1] == dict(role="assistant", content="错误")
    assert seen[2][0] == [dict(role="user", content="拿什么？")]
    assert len(logs) == 1 and logs[0]["full"] == ["错误", "红。"]
    assert results["answerable"]["match"] == 1 and results["multi_evidence"]["full_only"] == 0
    assert results["dialogues"]["exact"] == 0 and summary(sample())["multi_evidence"] == 1


def test_reject_teacher_gap_and_overlap():
    with pytest.raises(ValueError):
        list(group(sample()[1:]))
    with pytest.raises(ValueError):
        check_split(sample(), sample())
    other = sample()
    other[0]["messages"][0]["content"] = "不同故事。\n疑问？"
    with pytest.raises(ValueError):
        check_split(sample(), other)
    assert norm("A，b 2") == norm("ａＢ２")
    assert inputs(list(group(sample())), lambda requests: ["ok"] * len(requests)) == [["ok", "ok"]]
