from natlife.reminder_dialogue import State, step


def test_reminder_request_is_session_intent_not_false_delivery():
    state, reply = step(None, "明天早上八点提醒我吃药。", 50, 1, 0)
    assert isinstance(state, State)
    assert state.target_day == 51 and state.when == "明天" and state.period == "早上"
    assert state.hour == 8 and state.minute == 0 and state.action == "吃药"
    assert state.delivery == "unavailable_session_only"
    assert reply.details["event"] == "reminder" and reply.details["action"] == "store_intent"
    assert reply.details["intent_saved"] is True and reply.details["delivery"] is False
    assert reply.details["written"] is False and reply.details["fixed_persona"] is False
    assert reply.sources == (1,)
    assert "系统级闹钟" in reply.text or "可持久触发" in reply.text or "尚未接入" in reply.text
    assert "已经设置成功" in reply.text and "不能说" in reply.text or "不是“已完成”" in reply.text


def test_followup_recalls_action_and_matches_time_with_source():
    state, _ = step(None, "明天早上八点提醒我吃药。", 50, 1, 0)
    state, when = step(state, "那明天八点要做什么？", 50, 2, 1)
    assert when.details["action"] == "recall_time" and when.details["answered"] is True
    assert when.details["source"] == 1 and when.sources == (1,)
    assert "提醒你吃药" in when.text and "系统级提醒仍未设置" in when.text
    state, what = step(state, "我刚才让你提醒什么来着？", 50, 3, 0)
    assert what.details["action"] == "recall_action" and what.details["answered"] is True
    assert "明天早上08:00" in what.text or "明天早上08点00分" in what.text
    assert "吃药" in what.text and what.sources == (1,)


def test_wrong_time_cannot_borrow_action_and_cancel_clears_intent():
    state, _ = step(None, "明天早上八点提醒我吃药。", 50, 1, 0)
    state, wrong = step(state, "那后天八点要做什么？", 50, 2, 0)
    assert wrong.details["action"] == "time_mismatch" and wrong.details["answered"] is False
    assert state is not None and "不能套过去" in wrong.text
    state, cancel = step(state, "取消那个提醒吧。", 50, 3, 0)
    assert state is not None and state.active is False and state.closed_turn == 3
    assert cancel.details["action"] == "cancel" and cancel.details["delivery"] == "cancelled"
    state, again = step(state, "明天八点要做什么？", 50, 4, 0)
    assert again.details["action"] == "recall_cancelled" and again.details["answered"] is True
    assert "第 3 轮取消" in again.text and again.sources == (1, 3)


def test_reminder_quotes_meta_and_unparseable_time_do_not_store():
    for text in ("他说明天八点提醒我吃药。", "如果明天八点提醒我吃药会怎样？", "提醒我吃药是什么意思？"):
        state, reading = step(None, text, 50, 1, 0)
        assert state is None and reading is None, text
