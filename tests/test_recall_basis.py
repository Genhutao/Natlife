"""A reason must re-open the original witness. A remembered answer cannot supply it."""

from dataclasses import replace
from datetime import date
from types import SimpleNamespace as Bag

import pytest
import torch

from natlife.occasion_bank import Focus
from natlife.occasion_dialogue import present
from natlife.occasion_model import Reading
from natlife.recall_basis import after, propose
from natlife.trace_context import load

TODAY = date(2026, 12, 26).toordinal()


@pytest.fixture(scope="module")
def bank():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield load(reader="n1_trace_context_a")
    torch.set_num_threads(old)


def conversation(bank=None):
    from natlife.citation import Citation
    from natlife.grounded_voice import Voice
    system = Bag(occasions=bank, basis_reader=Citation.load("n1_recall_basis_b"),
                 grounded_voice=Voice.load("n1_grounded_voice_b"))
    return Bag(system=system, turn=4, active_role="none", suspended=None, delayed=None, simulation=None,
               floor_action="pass", diary=None, place_state=None, recall_basis=None)


def accept_recall(c, bank, habit, *, days=(0, 2, 5), value="馄饨"):
    state = None
    for i, d in enumerate(days, 1):
        row = Reading("record", "none", 0, 0, 0, ("阿越", "苍石巷", value, "", ""), 0.995, ())
        state = bank.step(state, None, TODAY + d, i, parsed=row)[0]
    c.turn = len(days) + 1
    day = state.day
    state = bank.advance(state, day, c.turn)
    anchors = (bank.cell("person", "阿越", c.turn), bank.cell("place", "苍石巷", c.turn))
    c.diary, answer = bank.answer(state, Focus("food", anchors, c.turn, day, habit))
    recall = present(bank, c.diary, answer)
    result = dict(operation=recall.report(), text=recall.text, style="occasion", sources=recall.sources,
                  ended=True, outgoing=True)
    c.recall_basis = after(c, result, day)
    return result, day


def reason(c, day):
    return propose(c, "你是怎么想起来的？", day, 0)


def test_slow_weights_and_dates_are_required(bank):
    c = conversation(bank)
    out, day = accept_recall(c, bank, True)
    assert out["sources"] == (1, 2, 3)
    assert c.recall_basis.kind == "habit"
    assert "馄饨" not in repr(c.recall_basis)
    # Remove all short events, leaving only the consolidated projection.
    c.diary = replace(c.diary, rows=(), postings={})
    result = propose(c, "你依据什么判断这是我的习惯？", day, 3)
    assert result.sources == (1, 2, 3)
    assert all(t in result.text for t in ("阿越", "苍石巷", "馄饨", "2026-12-26", "2026-12-28", "2026-12-31"))
    original = c.diary
    c.diary = replace(original, habits=())
    assert reason(c, day) is None
    c.diary = replace(original, habits=tuple(
        replace(x, direction=torch.zeros_like(x.direction)) for x in original.habits
    ))
    assert reason(c, day) is None
    c.diary = replace(original, habits=tuple(
        replace(x, support=x.support[:-1]) for x in original.habits
    ))
    assert reason(c, day) is None
    # The same turn numbers can identify a different world. Do not cite it.
    other = conversation(bank)
    accept_recall(other, bank, True, value="米糕")
    c.diary = replace(original, habits=other.diary.habits)
    assert reason(c, day) is None
    assert "米糕" in reason(other, day).text
    c.diary = original
    assert "馄饨" in reason(c, day).text


def test_same_day_or_two_dates_do_not_make_a_habit(bank):
    for days in ((0, 0, 0), (0, 4), (0, 1, 2)):
        c = conversation(bank)
        result, day = accept_recall(c, bank, True, days=days)
        assert result["operation"]["event"] != "answer"
        assert not c.recall_basis and reason(c, day) is None


def test_episodic_state_and_delivery_must_still_agree(bank):
    c = conversation(bank)
    result, day = accept_recall(c, bank, False, days=(0,))
    assert "馄饨" in reason(c, day).text
    old = c.diary
    pointer = c.recall_basis
    assert after(c, dict(tick=True, text=""), day) is pointer
    for extra in (dict(outgoing=False), dict(text=""), dict(ended=False), dict(corrected=True),
                  dict(sources=[1, 2]), dict(sources=[True]), dict(style="unrelated")):
        assert after(c, {**result, **extra}, day) is None
    assert after(c, result, day, forget=True) is None
    assert after(c, dict(tick=True, text=""), day+1) is None
    assert after(c, result, day+1) is None
    for state in (replace(old, pending=object()), replace(old, rows=()), replace(old, focus=None)):
        c.diary = state
        assert reason(c, day) is None
    c.diary = old
    row = old.rows[0]
    bad = replace(row, cells=tuple(replace(k, old=(1,)) if k.field == "food" else k for k in row.cells))
    c.diary = replace(old, rows=(bad,))
    assert reason(c, day) is None
    c.diary = replace(old, rows=(replace(row, happened=row.happened - 365),))
    assert reason(c, day) is None
    c.diary = old
    for k, v in (("floor_action", "quiet"), ("active_role", "cat"), ("simulation", object()),
                 ("suspended", True), ("delayed", True), ("turn", 3)):
        setattr(c, k, v)
        assert reason(c, day) is None
        setattr(c, k, getattr(conversation_for_restore, k))
    assert propose(c, "不用再解释你是怎么知道的。", day, 1) is None
    assert propose(c, "你刚刚问的哪件事？", day, 1) is None
    assert reason(c, day+1) is None
    assert reason(c, day).sources == (1,)


conversation_for_restore = Bag(floor_action="pass", active_role="none", simulation=None,
                               suspended=None, delayed=None, turn=2)


def test_verification_cannot_be_attributed_to_another_observer(bank):
    c = conversation(bank)
    key = ("thing", "口琴", "position")
    row = Bag(key=key, turn=1, day=TODAY, value="柜中", mode="verified", observer="我", chain=())
    c.place_state = Bag(focus=key, day=TODAY, pointed=4, rows=(row,))
    out = dict(text="已核实。", style="place", ended=True, outgoing=True, sources=(1,),
               operation=dict(status="confirmed"))
    c.recall_basis = after(c, out, TODAY)
    assert reason(c, TODAY).sources == (1,)
    row.observer = "别人"
    assert reason(c, TODAY) is None and after(c, out, TODAY) is None
    row.observer = "我"
    row.value = "别处"
    assert reason(c, TODAY) is None
    assert after(c, {**out, "operation": dict(status="confirmed", conflict=True)}, TODAY) is None
