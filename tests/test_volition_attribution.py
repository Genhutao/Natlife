"""Requester, performer and actor-owned desire are separate typed facts."""
from datetime import date

from natlife.volition_attribution import VolitionState, step

DAY = date.today().toordinal()


def test_explicit_request_denies_actor_owned_desire_without_losing_request():
    state, r = step(None, "我想让阿澈帮我拿包，不是阿澈自己想拿包。", DAY, 1, 0)
    assert isinstance(state, VolitionState) and r.details["event"] == "volition"
    assert r.details["action"] == "attribute_with_explicit_denial"
    assert r.details["requester"] == "我" and r.details["actor"] == "阿澈"
    assert r.details["action_original"] == "拿包"
    assert r.details["desire_holder"] == "我" and r.details["performer"] == "阿澈"
    assert r.details["actor_own_desire"] is False and r.details["request_present"] is True
    assert not r.details["executed"] and not r.details["written"] and not r.details["fixed_persona"]
    assert r.sources == (1,)
    assert any(word in r.text for word in ("不是", "否认", "否定"))


def test_reversed_clause_order_has_the_same_attribution():
    _, r = step(None, "不是阿澈自己想拿包，是我想让阿澈帮我拿包", DAY, 1, 1)
    assert r.details["action"] == "attribute_with_explicit_denial"
    assert r.details["requester"] == "我" and r.details["actor"] == "阿澈"
    assert r.details["actor_own_desire"] is False


def test_followups_resolve_holder_performer_and_explicit_desire_denial():
    state, _ = step(None, "我想让阿澈帮我拿包，不是阿澈自己想拿包。", DAY, 1, 0)
    _, holder = step(state, "那是谁的意愿？", DAY, 2, 0)
    assert holder.details["action"] == "resolve_desire_holder" and holder.details["desire_holder"] == "我"
    assert holder.details["actor"] == "阿澈" and holder.sources == (1,)
    _, actor = step(state, "谁来做拿包这个动作？", DAY, 3, 0)
    assert actor.details["action"] == "resolve_performer" and actor.details["performer"] == "阿澈"
    assert actor.details["requester"] == "我"
    _, desire = step(state, "阿澈自己愿意吗？", DAY, 4, 0)
    assert desire.details["action"] == "actor_desire_explicit_exclusion"
    assert desire.details["asked"] == "阿澈" and desire.details["actor_own_desire"] is False
    assert "不是" in desire.text or "明确" in desire.text


def test_request_alone_never_implies_actor_consent_or_execution():
    state, r = step(None, "我想让小红帮我拿包。", DAY, 1, 0)
    assert r.details["action"] == "attribute_request"
    assert r.details["actor_own_desire"] is None and r.details["executed"] is False
    _, unknown = step(state, "小红自己愿意吗？", DAY, 2, 0)
    assert unknown.details["action"] == "actor_desire_unknown" and unknown.details["actor_own_desire"] is None
    _, wrong = step(state, "阿澈想拿包吗？", DAY, 3, 0)
    assert wrong is None


def test_hypotheticals_and_roleplay_are_not_reclassified_as_ordinary_volition():
    for text in ("如果我想让阿澈帮我拿包", "我想让阿澈扮演小猫", "我想让你假装是骑士", "把这句话翻译成英语"):
        state, r = step(None, text, DAY, 1, 0)
        assert r is None, text


def test_surface_variants_keep_request_and_denial_distinct():
    texts = {step(None, "我想让阿澈帮我拿包，不是阿澈自己想拿包。", DAY, 1, v)[1].text for v in range(4)}
    assert len(texts) == 4
    assert all("阿澈" in t and any(word in t for word in ("不是", "否认", "否定")) for t in texts)
    assert all(word not in " ".join(texts) for word in ("蛋挞", "最喜欢", "已经完成"))
