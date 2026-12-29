"""Conditional clauses retain implication direction instead of becoming facts."""
from datetime import date

from natlife.conditional_plan import ConditionState, step

DAY = date.today().toordinal()


def test_comma_and_no_comma_condition_bind_clean_action():
    for text in ("如果明天不下雨，我就去公园。", "如果明天不下雨我就去公园"):
        state, r = step(None, text, DAY, 1, 0)
        assert r.details["event"] == "condition" and r.details["action"] == "store"
        assert r.details["condition"] == "明天不下雨" and r.details["action_original"] == "去公园"
        assert r.details["conditional"] and not r.details["certainty"] and not r.details["written"]
        assert r.sources == (1,) and isinstance(state, ConditionState)


def test_opposite_condition_is_not_inferred_or_reversed():
    state, first = step(None, "如果明天不下雨，我就去公园。", DAY, 1, 0)
    for asked in ("要是下雨呢？", "下雨的时候呢？"):
        _, r = step(state, asked, DAY, 2, 0)
        assert r.details["action"] == "opposite_not_specified"
        assert r.details["relation"] == "opposite_polarity" and r.details["inferred"] is None
        assert r.details["action_original"] == "去公园" and r.sources == (1,)
        assert "没有说" in r.text or "缺一条反向规则" in r.text or "不能推出" in r.text
    _, unrelated = step(state, "那如果下暴雨呢？", DAY, 2, 0)
    assert unrelated.details["action"] == "unrelated_condition" and unrelated.details["inferred"] is None


def test_same_condition_retrieves_action_but_not_unconditional_certainty():
    state, _ = step(None, "如果明天不下雨我就去公园", DAY, 1, 0)
    _, same = step(state, "要是不下雨呢？", DAY, 2, 0)
    assert same.details["action"] == "same_condition" and "去公园" in same.text
    for asked, action in (("那明天一定去公园吗？", "conditional_not_certain"),
                          ("那明天会去公园吗？", "conditional_query")):
        _, r = step(state, asked, DAY, 3, 0)
        assert r.details["action"] == action and not r.details["certainty"]
        assert "条件" in r.text and "去公园" in r.text


def test_second_explicit_rule_can_answer_its_own_condition():
    state, _ = step(None, "如果明天不下雨，我就去公园。", DAY, 1, 0)
    state, r = step(state, "如果明天下雨我就带伞。", DAY, 2, 0)
    assert r.details["action"] == "store" and r.details["action_original"] == "带伞"
    _, chosen = step(state, "下雨的时候呢？", DAY, 3, 0)
    assert chosen.details["action"] == "same_condition" and "带伞" in chosen.text
    assert chosen.sources == (2,)


def test_hedges_questions_and_expired_rules_do_not_create_plan():
    for text in ("如果我没记错，你是阿澈。", "如果下雨怎么办？"):
        state, r = step(None, text, DAY, 1, 0)
        assert r is None, text
    state, practical = step(None, "要是你不方便，就算了。", DAY, 1, 0)
    assert practical.details["action"] == "store"
    assert practical.details["condition"] == "你不方便" and practical.details["action_original"] == "算了"
    state, _ = step(None, "如果明天不下雨我就去公园", DAY, 1, 0)
    _, expired = step(state, "要是下雨呢？", DAY + 3, 9, 0)
    assert expired is None
    _, too_far = step(state, "要是下雨呢？", DAY, 10, 0)
    assert too_far is None


def test_surface_variants_do_not_force_a_persona_or_fact():
    texts = {step(None, "如果明天不下雨我就去公园", DAY, 1, v)[1].text for v in range(4)}
    assert len(texts) == 4
    assert all("不是" in text or "不" in text for text in texts)
    assert all(word not in " ".join(texts) for word in ("蛋挞", "最喜欢", "性格"))


def test_condition_followup_with_destination_question_does_not_invent_plan():
    state, first = step(None, "如果明天下雨，我们就不去公园。", DAY, 1, 0)
    assert first.details["action"] == "store"
    _, asked = step(state, "那如果明天下雨，我们去哪儿？", DAY, 2, 0)
    assert asked.details["action"] == "action_unspecified"
    assert asked.details["condition"] == "明天下雨"
    assert asked.details["question"] == "我们去哪儿"
    assert asked.details["inferred"] is None and asked.details["written"] is False
    assert asked.sources == (1,)
    assert "没有说" in asked.text or "未规定" in asked.text or "缺口" in asked.text
    assert "不去公园" in asked.text


def test_condition_followup_can_check_known_action_or_unrelated_condition():
    state, _ = step(None, "如果明天下雨，我们就不去公园。", DAY, 1, 0)
    _, same = step(state, "那如果明天下雨，我们还去公园吗？", DAY, 2, 0)
    assert same.details["action"] == "same_condition_checked"
    assert same.details["action_original"] == "不去公园"
    _, other = step(state, "那如果明天下雪，我们去哪儿？", DAY, 2, 0)
    assert other.details["action"] == "unrelated_condition"
    assert other.details["inferred"] is None
