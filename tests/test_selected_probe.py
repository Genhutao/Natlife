"""The Adhara generation arm only receives its selected events and genuine answers."""

import pytest

from natlife.event_salience import EventMemory
from natlife.selected_probe import prepare


class Stub:
    def __init__(self):
        self.calls = []

    def recall(self, memory, questions):
        self.calls.append(tuple(questions))
        return [8]


def test_prior_answers_preserved_but_prior_evidence_dropped_by_default():
    reader = Stub()
    state = EventMemory((3, 8, 13), ("甲原来在后院。", "甲搬去北街了。", "乙一直没动。"))
    past = [("原先在哪？", "未知。")]
    result, ids = prepare(reader, state, past, "现在呢？")
    assert reader.calls == [("原先在哪？", "现在呢？")]
    assert ids == [8]
    assert result == [
        {"role": "user", "content": "甲搬去北街了。\n原先在哪？"},
        {"role": "assistant", "content": "未知。"},
        {"role": "user", "content": "现在呢？"},
    ]
    assert past == [("原先在哪？", "未知。")]


def test_carry_unions_chronologically_and_refuses_unretained_ids():
    reader = Stub()
    state = EventMemory((3, 8, 13), ("甲", "乙", "丙"))
    result, ids = prepare(reader, state, [], "问题", (8, 3))
    assert result[0]["content"] == "甲乙\n问题"
    assert ids == [3, 8]
    with pytest.raises(KeyError):
        prepare(reader, state, [], "问题", (9,))
