"""Explicit comparisons are understood without inventing facts or a persona."""
from natlife.comparison_dialogue import parse, propose
from natlife.dialogue_repair import propose as repair


def test_common_comparison_shapes_bind_two_objects():
    cases = {
        "行星齿轮和开普勒轨道的异同": ("行星齿轮", "开普勒轨道", "similarities_and_differences"),
        "咖啡和茶的区别是什么": ("咖啡", "茶", "similarities_and_differences"),
        "目标和计划有什么不同": ("目标", "计划", "similarities_and_differences"),
        "咖啡和茶哪个好": ("咖啡", "茶", "comparison"),
        "蓝紫色和蓝色一样吗": ("蓝紫色", "蓝色", "equality"),
        "比较一下齿轮和轨道": ("齿轮", "轨道", "comparison"),
    }
    for text, expected in cases.items():
        found = parse(text)
        assert found is not None, text
        assert (found["left"], found["right"], found["relation"]) == expected


def test_comparison_does_not_force_world_answer_or_persona():
    for variant in range(8):
        r = propose("行星齿轮和开普勒轨道的异同", 4, variant)
        assert r is not None and r.details["event"] == "comparison"
        assert r.details["answered"] is False and r.details["written"] is False
        assert r.details["grounded"] is False and r.details["fixed_persona"] is False
        assert "行星齿轮" in r.text and "开普勒轨道" in r.text
        assert all(word not in r.text for word in ("蛋挞", "最喜欢的", "脾气", "性格"))


def test_hypothetical_translation_and_ordinary_speech_stay_out():
    for text in (
        "如果行星齿轮和开普勒轨道的异同",
        "把“咖啡和茶的区别”翻译成英语",
        "我和朋友吵了一架",
        "今天天气很好和昨天差不多",
        "比如咖啡和茶有什么区别",
    ):
        assert parse(text) is None, text


def test_followup_decomposition_keeps_objects_and_source():
    r = propose("目标和计划有什么不同", 1, 0)
    assert r is not None and r.state.kind == "comparison"
    follow = repair(r.state, "尝试拆解理解一下呢？", 2, 1)
    assert follow is not None and follow.details["prior"] == "comparison"
    assert follow.sources == (1,) and follow.details["answered"] is False
    assert "目标" in follow.text and "计划" in follow.text
