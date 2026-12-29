from natlife.translation_filter import complete_target, content_preserved, filter_rows


def test_filter_rejects_fallback_entity_swap_and_incomplete_japanese():
    rows = [
        {"target": "こんにちは", "meta": {"target_language": "ja", "translation_teacher": "gemma-3-4b-it", "source": "你好", "back_translation": "你好"}},
        {"target": "コーヒー", "meta": {"target_language": "ja", "translation_teacher": "gemma-3-4b-it", "source": "我想喝热水", "back_translation": "我想喝咖啡"}},
        {"target": "よかったあなたがまだ", "meta": {"target_language": "ja", "translation_teacher": "gemma-3-4b-it", "source": "我很高兴你还在", "back_translation": "很高兴你还在"}},
        {"target": "こんにちは", "meta": {"target_language": "ja", "translation_teacher": "qwen3.5-4b", "source": "你好", "back_translation": "你好"}},
    ]
    accepted, rejected = filter_rows(rows)
    assert len(accepted) == 1 and accepted[0]["meta"]["source"] == "你好"
    assert rejected["fallback_teacher"] == 1 and rejected["entity_mismatch"] == 1
    assert rejected["incomplete_or_invalid_target"] == 1
    assert content_preserved("我想喝一杯热水", "我想喝热水") and not content_preserved("我想喝一杯热水", "我想喝咖啡")
    assert complete_target("ja", "こんにちは") and not complete_target("ja", "よかったあなたがまだ")
