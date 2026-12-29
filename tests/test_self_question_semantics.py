"""Open self questions are paraphrased before broad topic heads can hallucinate."""
from natlife.self_question_dialogue import propose


def test_negative_taste_and_aesthetic_questions_are_not_misread_as_food_action():
    for index, text in enumerate(("你不喜欢吃什么", "你最讨厌什么颜色")):
        r = propose(text, 3, index)
        assert r and r.details["category"].startswith("negative_")
        assert r.details["answered"] is False and r.details["fixed_persona"] is False
    food = propose("你不喜欢吃什么", 3, 0)
    color = propose("你最讨厌什么颜色", 3, 1)
    assert "口味" in food.text or "反感" in food.text
    assert color.details["category"] == "negative_color"
    assert "颜色" in color.text and "口味" not in color.text
    for index in range(4):
        r = propose("你觉得蓝色好看吗", 4, index)
        assert r and r.details["category"] == "judgement"
        assert r.details["object"] == "蓝色" and r.details["dimension"] == "好看"
        assert "蓝色" in r.text and "吃" not in r.text
        assert r.details["fixed_persona"] is False


def test_self_desire_and_trait_questions_do_not_invent_persona_answers():
    for index, text in enumerate(("你想成为人类吗", "你希望自己变聪明吗")):
        r = propose(text, 5, index)
        assert r and r.details["category"] == "desire"
        assert r.details["answered"] is False and r.details["fixed_persona"] is False
        assert "愿望" in r.text or "方向" in r.text or "愿望" in r.text
    r = propose("你觉得自己幽默吗", 6, 2)
    assert r and r.details["category"] == "self_judgement"
    assert r.details["object"] == "幽默" and "不能" in r.text


def test_capability_questions_make_honest_distinctions():
    cook = propose("你会做饭吗", 7, 0)
    assert cook and cook.details["object"] == "做饭"
    assert "实际" in cook.text and "没有" in cook.text
    code = propose("你会编程吗", 8, 1)
    assert code and code.details["object"] == "编程"
    assert "正确性" in code.text and "不能保证" in code.text
    physical = propose("你会游泳吗", 9, 2)
    assert physical and physical.details["object"] == "游泳"
    assert "身体" in physical.text and "不能" in physical.text


def test_outer_scope_and_unrelated_questions_stay_out():
    assert propose("她说你想成为人类吗", 1, 0) is None
    assert propose("如果我想成为人类吗", 1, 0) is None
    assert propose("你会记得我说了什么吗", 1, 0) is None


def test_open_identity_character_hobby_and_ability_questions_stay_semantic():
    cases = (
        ("你是什么样的人？", "identity"),
        ("你是一个什么样的人？", "identity"),
        ("你的性格是什么？", "character"),
        ("你是什么样的性格？", "character"),
        ("你有什么爱好？", "interest"),
        ("你的爱好是什么？", "interest"),
        ("你平时喜欢做什么？", "interest"),
        ("你喜欢听故事吗？", "preference"),
        ("你觉得你聪明吗？", "self_judgement"),
    )
    forbidden = ("我喜欢听你讲新东西", "偏爱寻找联系", "人类是一种群居", "蛋挞", "记忆有范围")
    for index, (text, category) in enumerate(cases):
        for variant in range(4):
            r = propose(text, 8 + index, variant)
            assert r is not None, text
            assert r.details["category"] == category, (text, r.details)
            assert r.details["answered"] is False
            assert r.details["fixed_persona"] is False
            assert all(word not in r.text for word in forbidden), (text, r.text)
    assert propose("你喜欢我吗？", 9, 0) is None


def test_self_question_particles_do_not_become_part_of_the_object():
    story = propose("你喜欢听故事吗？", 10, 0)
    assert story and story.details["object"] == "故事"
    smart = propose("你觉得你聪明吗？", 10, 0)
    assert smart and smart.details["object"] == "聪明"


def test_tears_question_distinguishes_body_from_subjective_feeling():
    for index, text in enumerate(("你哭了吗？", "你会哭吗", "你现在在哭吗？", "你流过眼泪吗")):
        r = propose(text, 12, index)
        assert r and r.details["category"] == "embodied_emotion"
        assert r.details["object"] in ("哭", "流泪", "掉眼泪", "流眼泪", "流过眼泪", "掉过眼泪")
        assert r.details["embodied"] is False and r.details["fixed_persona"] is False
        assert any(word in r.text for word in ("身体", "泪腺", "实体"))
        assert any(word in r.text for word in ("主观", "心理", "文本", "文字", "情绪", "感受"))
    assert propose("他哭了吗？", 12, 0) is None
    assert propose("你哭什么呀？", 12, 0) is None
