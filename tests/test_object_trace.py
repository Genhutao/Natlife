"""Object-location reports preserve source and never claim current verification."""
from datetime import date

from natlife.object_trace import ObjectState, step

DAY = date.today().toordinal()


def test_left_object_records_last_reported_place_without_current_certainty():
    state, r = step(None, "回家路上我把那本讲星星的书落在公交车上了。", DAY, 4, 0)
    assert isinstance(state, ObjectState) and r.details["event"] == "object_trace"
    assert r.details["action"] == "remember_last_seen"
    assert r.details["object"] == "讲星星的书" and r.details["place"] == "公交车"
    assert r.details["epistemic"] == "reported_last_known"
    assert not r.details["current_verified"] and not r.details["written"]
    assert r.sources == (4,)


def test_open_and_specific_location_queries_resolve_antecedent_and_source():
    state, _ = step(None, "回家路上我把那本讲星星的书落在公交车上了。", DAY, 4, 0)
    _, open_q = step(state, "那本书现在可能在哪儿？", DAY, 5, 1)
    assert open_q.details["action"] == "recall_last_known" and open_q.sources == (4,)
    assert open_q.details["last_known"] == "公交车" and not open_q.details["current_verified"]
    assert "最后" in open_q.text
    assert any(word in open_q.text for word in ("核实", "去向会变", "无法确认", "不能确认"))
    _, specific = step(state, "它还在公交车上吗？", DAY, 5, 2)
    assert specific.details["action"] == "current_location_uncertain"
    assert specific.details["asked"] == "公交车" and not specific.details["current_verified"]
    assert "不能确认" in specific.text or "不能保证" in specific.text or "当前已核实" in specific.text


def test_later_report_replaces_same_object_clue_but_keeps_other_objects():
    state, _ = step(None, "我把钥匙落在公司了。", DAY, 1, 0)
    state, _ = step(state, "我把手机忘在地铁里了。", DAY, 2, 0)
    _, key = step(state, "我的钥匙还在公司吗？", DAY, 3, 0)
    _, phone = step(state, "手机现在在哪？", DAY, 4, 1)
    assert key.details["object"] == "钥匙" and key.details["last_known"] == "公司"
    assert phone.details["object"] == "手机" and phone.details["last_known"] == "地铁里"
    state, _ = step(state, "后来我把钥匙留在家里了。", DAY, 5, 0)
    _, changed = step(state, "钥匙最后在哪？", DAY, 6, 0)
    assert changed.details["last_known"] == "家里" and changed.sources == (5,)
    _, phone_still = step(state, "手机在哪？", DAY, 6, 1)
    assert phone_still.details["last_known"] == "地铁里"


def test_hypotheticals_questions_and_expired_reports_stay_out():
    for text in ("如果我把钥匙落在公司会怎样？", "我可能把书落在哪儿？", "把这句话翻译成英语"):
        state, r = step(None, text, DAY, 1, 0)
        assert r is None, text
    state, _ = step(None, "我把钥匙落在公司了。", DAY, 1, 0)
    _, expired = step(state, "钥匙在哪？", DAY + 3, 5, 0)
    assert expired is None


def test_four_surface_forms_remain_reported_not_verified():
    texts = {step(None, "我把钥匙落在公司了。", DAY, 1, v)[1].text for v in range(4)}
    assert len(texts) == 4
    joined = " ".join(texts)
    assert "核实" in joined and "最后" in joined
