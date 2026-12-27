"""A single message can preserve three independently typed place observations."""
from dataclasses import replace

from natlife.claims_dynamics import Evidence
from natlife.claims_runtime import Reading
from natlife.place_dialogue import CompoundPlaces
from natlife.place_runtime import PlaceLedger

KEY = ("thing", "围巾", "position")


class Reader:
    def __init__(self):
        self.calls = []

    def step(self, state, text, turn, day, **kwargs):
        self.calls.append((text, turn))
        trace = state or PlaceLedger(day=day)
        row = Evidence(KEY, "客厅", "report", turn, day, text[:2])
        return replace(trace, rows=(*trace.rows, row), focus=KEY, pointed=turn), Reading(
            "answer", (turn,), 0.9, "assert", "rumour", ("hearsay",), False, True, False
        )


def test_compound_folds_subturns_and_keeps_evidence_order():
    inner = Reader()
    reader = CompoundPlaces(inner)
    state, answer = reader.step(None, "小娴说在车里，阿澈说在车里，我亲眼看到在客厅。", 11, 90)
    assert [(x[:2], t) for x, t in inner.calls] == [
        ("小娴", 11), ("阿澈", 12), ("我亲", 13)
    ]
    assert [r.turn for r in state.rows] == [11, 11, 11] and state.pointed == 11
    assert answer.sources == (11,)


def test_partial_parse_falls_back_to_the_original_whole_message():
    class Half(Reader):
        def step(self, state, text, turn, day, **kwargs):
            self.calls.append((text, turn))
            if "我" not in text:
                return state, None
            return super().step(state, text, turn, day, **kwargs)

    inner = Half()
    reader = CompoundPlaces(inner)
    sentinel = PlaceLedger(day=90)
    state, answer = reader.step(sentinel, "嗯，我亲眼看到围巾在客厅。", 11, 90)
    assert answer is not None
    assert inner.calls[-1] == ("嗯，我亲眼看到围巾在客厅。", 11)
    assert state.pointed == 11
