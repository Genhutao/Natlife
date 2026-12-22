"""The Adhara generation arm only receives its selected events and genuine answers."""

import pytest

from natlife.event_salience import EventMemory
from natlife.selected_probe import prepare
from natlife.selection_diagnosis import analyze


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


def test_provenance_breakdown_separates_lucky_hits_from_unsupported_answers():
    def row(i, text, hit, refs):
        return dict(
            i=i, j=1, kind="belief", text=text, expected="北山", gold=[1, 2], selected=refs, hit=hit
        )

    records = [
        row(0, "北山。", True, [2]),
        row(1, "其实是北山。", True, [1, 2]),
        row(2, "答不出", False, [1, 2]),
        row(3, "东城", False, []),
        row(4, "北山", True, [1, 2]),
    ]
    cell = analyze(records)["belief/2"]
    assert cell["n"] == 5 and cell["complete"] == 3 and cell["exact"] == 2
    assert cell["grounded_exact"] == 1 and cell["hit_missing_evidence"] == 1
    assert cell["missed_with_evidence"] == 1 and cell["missed_without_evidence"] == 1
    assert cell["extra_text"] == 1
    with pytest.raises(ValueError):
        analyze(records + records)
    with pytest.raises(ValueError):
        analyze([row(0, "北山", False, [])])
