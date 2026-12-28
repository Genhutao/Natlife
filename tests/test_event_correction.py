"""Explicit contrast corrections parse only the user's own event changes."""
from natlife.event_correction import parse


def test_correction_parser_extracts_day_negation_and_replacement():
    c = parse("我昨天不是吃了锅贴，是吃了饺子。")
    assert c == {
        "day": "昨天", "verb": "吃", "wrong": "锅贴", "right": "饺子",
        "statement": "我昨天吃了饺子。", "field": "food",
    }
    assert parse("她昨天不是吃了锅贴，是吃了饺子。") is None
    assert parse("我昨天不是吃了饺子，是吃了饺子。") is None
    assert parse("我昨天是不是吃了饺子？") is None
