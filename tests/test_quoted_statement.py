from natlife.quoted_statement import step


def test_quoted_first_person_and_negative_question_keep_polarity():
    state, first = step(None, "小明说“我明天不来”。", 1, 0)
    assert state is not None and first is not None
    assert first.details["event"] == "quoted_statement"
    assert first.details["reporter"] == "小明" and first.details["subject"] == "小明"
    assert first.details["quoted_time"] == "明天" and first.details["predicate"] == "来"
    assert first.details["negated"] is True and first.details["modality"] == "reported_quote"
    assert first.details["fact_status"] == "quoted_not_observed"
    assert first.details["observed"] is None and first.details["written"] is False
    assert first.sources == (1,)
    assert "引号" in first.text and "否定" in first.text

    state, asked = step(state, "小明明天来吗？", 2, 1)
    assert asked is not None and asked.details["action"] == "answer_from_quote"
    assert asked.details["asked_negative"] is False
    assert asked.details["quoted_negative"] is True and asked.details["polarity_match"] is False
    assert asked.details["fact_status"] == "quoted_not_observed"
    assert asked.details["observed"] is None and asked.sources == (1,)
    assert "否定" in asked.text or "不来" in asked.text
    assert "转述" in asked.text and "核实" in asked.text


def test_quoted_third_person_positive_and_negative_followups():
    state, first = step(None, "小红说“小明明天不来”。", 3, 0)
    assert state.subject == "小明" and state.reporter == "小红" and state.negative is True
    assert "引语中明确提到的主体是小明" in first.text
    assert "把“我”还原" not in first.text
    state, positive = step(state, "小明明天来吗？", 4, 0)
    assert positive.details["action"] == "answer_from_quote" and "否定" in positive.text
    state, negative = step(state, "小明明天不来吗？", 5, 0)
    assert negative.details["action"] == "answer_from_quote"
    assert negative.details["asked_negative"] is True and negative.details["polarity_match"] is True
    assert "一致" in negative.text or "否定" in negative.text


def test_quoted_action_mismatch_and_expiry_do_not_invent_answer():
    state, _ = step(None, "小明说“我明天不来”。", 2, 0)
    state, other = step(state, "小明明天去吗？", 3, 0)
    assert other.details["action"] == "quote_action_mismatch"
    assert other.details["asked_action"] == "去" and other.details["observed"] is None
    assert "没有说明" in other.text or "不同" in other.text
    _, expired = step(state, "小明明天来吗？", 8, 0)
    assert expired is None


def test_quoted_false_pronoun_binding_is_rejected():
    for text in ("小明说“他明天不来”。", "小明说明天不来。", "他说“我明天不来”。"):
        state, reading = step(None, text, 1, 0)
        assert state is None and reading is None, text
