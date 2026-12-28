"""Ordered instructions are understood without being misreported as executed."""
from datetime import date

from natlife.procedure_plan import ProcedureState, concrete, parse, step

DAY = date.today().toordinal()


def test_explicit_ordered_instructions_preserve_steps_and_order():
    for text in ("先把窗户关上，再把灯关掉，最后锁门。", "先关窗再关灯最后锁门"):
        actions = parse(text)
        assert len(actions) == 3 and actions[-1] == "锁门", text
        state, r = step(None, text, DAY, 1, 0)
        assert isinstance(state, ProcedureState) and r.details["event"] == "procedure"
        assert r.details["action"] == "store" and r.details["count"] == 3
        assert not r.details["executed"] and r.details["status"] == "unknown"
        assert r.sources == (1,) and not r.details["written"]


def test_last_first_and_full_order_queries_return_requested_sequence():
    state, _ = step(None, "先把窗户关上，再把灯关掉，最后锁门。", DAY, 1, 0)
    for asked in ("哪件事最后做？", "最后一步是什么？", "哪一步最后执行？"):
        _, r = step(state, asked, DAY, 2, 0)
        assert r.details["action"] == "recall_last" and r.details["step"] == "锁门"
        assert r.details["order"] == 3 and not r.details["executed"] and r.sources == (1,)
    _, first = step(state, "第一件事是什么？", DAY, 3, 0)
    assert first.details["step"] == "把窗户关上" and first.details["order"] == 1
    _, order = step(state, "顺序是什么？", DAY, 4, 0)
    assert order.details["steps"] == ["把窗户关上", "把灯关掉", "锁门"]


def test_completion_question_reports_request_but_not_execution():
    state, _ = step(None, "先把窗户关上，再把灯关掉，最后锁门。", DAY, 1, 0)
    _, closed = step(state, "窗户关了吗？", DAY, 2, 0)
    assert closed.details["action"] == "requested_status_unknown"
    assert closed.details["requested"] is True and not closed.details["executed"]
    assert closed.details["status"] == "unknown" and closed.sources == (1,)
    _, opened = step(state, "开窗了吗？", DAY, 3, 0)
    assert opened.details["action"] == "opposite_status_unknown"
    assert opened.details["asked"] == ["窗户", "open"] and not opened.details["executed"]
    _, unrelated = step(state, "空调关了吗？", DAY, 4, 0)
    assert unrelated.details["action"] == "unrequested_status" and unrelated.details["status"] == "not_requested"


def test_questions_hypotheticals_and_unrelated_speech_do_not_create_plan():
    for text in ("先别说话。", "如果先关窗再关灯呢？", "关窗了吗？", "先吃饭。", "这句话怎么翻译？"):
        state, r = step(None, text, DAY, 1, 0)
        assert r is None, text
    assert concrete("把窗户关上") == ("窗户", "close") and concrete("开窗") == ("窗户", "open")
    assert concrete("锁门") == ("门", "lock") and concrete("吃饭") is None


def test_surface_variants_never_claim_execution():
    texts = {step(None, "先关窗再关灯最后锁门", DAY, 1, v)[1].text for v in range(4)}
    assert len(texts) == 4
    joined = " ".join(texts)
    assert "没有执行" in joined and "执行状态" in joined
    assert all(word not in joined for word in ("已经完成", "蛋挞", "性格"))
