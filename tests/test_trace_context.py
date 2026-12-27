"""Structural verification for learned retrieval and context-conditioned consolidation."""

import io
from dataclasses import replace
from random import Random

import pytest
import torch

from natlife.occasion_bank import Diary, Focus
from natlife.occasion_dialogue import resolve
from natlife.occasion_habits import Witness
from natlife.occasion_link import load as load_base
from natlife.occasion_model import Reading
from natlife.occasion_state import dump, load
from natlife.trace_context import Index, TraceBank, bits, index, walk
from natlife.trace_context_cases import MODES, RUNS, SEEDS, generate, repeat
from natlife.trace_context_habits import sequences


@pytest.fixture(scope="module")
def nets():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    base = load_base(capacity=492, verify=True)
    yield base, TraceBank.from_bank(base)
    torch.set_num_threads(count)


def obs(person="沈秋", place="亭北巷", meal="豆花", activity="", action="record", offset=0):
    return Reading(action, "none", offset, 0, 0, (person, place, meal, activity, ""), 0.995, ())


def heard(bank, state, item, date=100):
    turn = state.turn + 1 if state else 1
    return bank.step(state, None, date, turn, parsed=item)[0]


def focus(bank, state, *, habit=False):
    when = state.turn + 1
    cues = (bank.cell("person", "沈秋", when), bank.cell("place", "亭北巷", when))
    return Focus("food", cues, when, state.day, habit)


def test_fixed_material_and_independent_repetitions():
    from natlife.trace_context_audit import freeze

    for split in SEEDS:
        freeze(split)
        for run in range(RUNS[split]):
            a, b = (generate(split, run, 12, i) for i in (0, 1))
            assert a.source == b.source
            assert sum(x.text != y.text for x, y in zip(a.history, b.history, strict=True)) == 1
            assert [q.text for q in a.queries] == [q.text for q in b.queries]
            assert a.queries[0].value != b.queries[0].value
            for mode in MODES:
                seq = repeat(split, run, mode, 0)
                if mode in {"same", "single", "retold"}:
                    assert len(set(seq.days)) == 1
                if mode == "collision":
                    assert len(set(seq.days)) == 3 and seq.supports == (1, 3, 5)


def test_positive_sketch_never_substitutes_for_factors(nets, monkeypatch):
    # Every cue maps to exactly the same bit in this constructed collision.
    monkeypatch.setattr("natlife.trace_context.bits", lambda address: 1)
    _, bank = nets
    state = heard(bank, None, obs(place="在别处"))
    state = heard(bank, state, obs(person="许岚"))
    request = focus(bank, state)
    result, cursor = walk(bank, state, request)
    assert cursor is None
    assert result.status == "missing" and not result.sources and not result.value
    assert sum(result.visits) > 0
    assert state.postings.sketches == (1, 1)
    with pytest.raises(ValueError, match="chronology"):
        index(replace(state, rows=state.rows[::-1]))


def test_broken_partial_entrance_cannot_grant_uniqueness(nets):
    base, bank = nets
    state = heard(bank, None, obs())
    state = heard(bank, state, obs(meal="芋圆"))
    q = focus(bank, state)
    out, _ = walk(bank, state, q)
    key = next(x.address for x in q.anchors if x.field == out.probes[0])
    entries = dict(state.postings)
    entries[key] = entries[key][:1]
    damaged = replace(state, postings=replace(state.postings, lists=entries))
    scans = []
    after, cursor = walk(bank, damaged, q, scans=scans)
    assert cursor is None and after.status == "ambiguous" and not after.sources
    assert len(set(after.probes)) == 2 and scans[0].integrity == "damaged"
    assert after.visits[0] == 0
    assert base.retrieve(damaged, q, mode="walk").status == "answer"
    closed, _ = walk(bank, damaged, q, mask=tuple(c.field for c in q.anchors))
    assert closed.status == "missing" and not closed.sources


def test_missing_payload_remains_a_live_alternative(nets):
    _, bank = nets
    state = heard(bank, None, obs())
    state = heard(bank, state, obs(meal="", activity="看画展"))
    out, _ = walk(bank, state, focus(bank, state))
    assert out.status == "unverified" and not out.sources and not out.episode


def test_rare_union_can_resume_without_treating_an_untested_row_as_evidence(nets):
    _, bank = nets
    state = heard(bank, None, obs())
    for j in range(45):
        state = heard(bank, state, obs(place=f"西桥{j}"))
        state = heard(bank, state, obs(person=f"许岚{j}"))
    current = bank.advance(state, 101, state.turn + 1)
    req = focus(bank, current)
    got, _ = walk(bank, current, req)
    first = (got.probes[0],)
    unfinished, cursor = walk(bank, current, req, budget=1, mask=first)
    assert unfinished.status == "budget" and cursor and not unfinished.sources
    final, cursor2 = bank.resume_walk(bank, current, req, cursor=cursor, mask=first)
    assert cursor2 is None and final.value == "豆花" and final.sources == (1,)
    assert final.discovered > 1 and final.visits[0] == 0 and len(set(final.probes)) == 2
    assert sum(final.visits) < 6
    with pytest.raises(ValueError, match="another question"):
        walk(bank, current, replace(req, target="day"), cursor=cursor)
    with pytest.raises(ValueError, match="another question"):
        walk(bank, replace(current, turn=current.turn + 1), req, cursor=cursor)


def test_multi_context_support_is_not_a_vote_per_retelling():
    rng = Random(171693)
    bucket = []
    for day in [12, 14, 16]:
        for condition in ("first", "second"):
            for _ in range(rng.randrange(1, 6)):
                i = len(bucket) + 1
                bucket.append(Witness(day, i, 0.99, 0.5, (i,), ((condition, (i,)),)))
    paths = list(sequences(bucket))
    assert len(paths) == 2
    assert {tuple(w.day for w in v) for v in paths} == {(12, 14, 16)}
    assert {tuple(w.conditions[0][0] for w in v) for v in paths} == {
        ("first",) * 3,
        ("second",) * 3,
    }
    assert not list(sequences([replace(w, day=12) for w in bucket]))


def test_cross_day_conflict_cold_reload_and_deletion(nets):
    base, net = nets
    current = parent = None
    for when in (80, 82, 84):
        for item in (obs(), obs(person="杜宁", place="文溪路")):
            current = heard(net, current, item, when)
            parent = heard(base, parent, item, when)
    q = focus(net, current, habit=True)
    assert base.retrieve(parent, q).status == "missing"
    exported = io.BytesIO()
    torch.save(dump(net, current), exported)
    assert "豆花".encode() not in exported.getvalue()
    exported.seek(0)
    cold = load(net, torch.load(exported, map_location="cpu", weights_only=True), 84, 6)
    without_rows = replace(cold, rows=(), postings=None)
    restored = net.advance(without_rows, 108, 7)
    assert not restored.rows and not restored.focus and restored.previous == 0
    out = net.retrieve(restored, q)
    assert out.value == "豆花" and out.sources == (1, 3, 5)
    assert dict(out.trace) == {
        "person": (1, 3, 5),
        "place": (1, 3, 5),
        "food": (1, 3, 5),
    }
    empty = replace(restored, habits=())
    assert net.retrieve(empty, q).status == "missing"
    zeroed = replace(
        restored,
        habits=tuple(replace(h, direction=torch.zeros_like(h.direction)) for h in restored.habits),
    )
    assert net.retrieve(zeroed, q).status == "missing"
    assert net.retrieve(net.advance(restored, 984, 8), q).status == "missing"
    assert net.retrieve(current, q).value == "豆花"


def test_amendment_changes_only_the_implicated_context(nets):
    _, net = nets
    current = None
    for when in (80, 82, 84):
        for item in (obs(person="杜宁", place="文溪路"), obs()):
            current = heard(net, current, item, when)
    old = focus(net, current, habit=True)
    assert net.retrieve(current, old).sources == (2, 4, 6)
    changed = heard(
        net,
        current,
        obs(
            action="amend",
            meal="葱花饼",
            person="",
            place="",
            offset=-1,
        ),
        84,
    )
    assert net.retrieve(changed, old).status == "missing"
    keep = replace(old, anchors=(net.cell("person", "杜宁", 8),))
    assert net.retrieve(changed, keep).sources == (1, 3, 5)
    dated = replace(old, anchors=(*old.anchors, net.cell("day", "84", 8)), habit=False)
    answer = net.retrieve(changed, dated)
    assert answer.sources == (6, 7) and answer.displaced == (6,) and answer.value == "葱花饼"
    assert net.retrieve(current, dated).value == "豆花"


def test_no_address_is_read_after_all_events_are_gone(nets):
    _, bank = nets
    empty = index(Diary(turn=2, day=101))
    assert isinstance(empty.postings, Index) and not empty.postings
    out, cursor = walk(bank, empty, focus(bank, empty))
    assert not cursor and not out.sources and out.status == "missing"
    state, _ = resolve(bank, None, "昨天我中午和乐欣在松溪路吃了胡萝卜粥。", 103, 1)
    assert state.turn == 1
    expired = bank.advance(state, 200, 2)
    assert not expired.rows and len(expired.postings) == 0


def test_crossed_contexts_admit_only_observed_combinations(nets):
    _, bank = nets
    diary = None
    for day in (80, 82, 84):
        for row in (obs(), obs(place="山林路"), obs(person="郁晓")):
            diary = heard(bank, diary, row, day)
    cold = replace(diary, rows=(), postings=None)
    query = focus(bank, cold, habit=True)
    assert bank.retrieve(cold, query).sources == (1, 4, 7)
    # Both cues occur often, but their intersection was never observed.
    missing = replace(
        query, anchors=(bank.cell("person", "郁晓", 10), bank.cell("place", "山林路", 10))
    )
    assert bank.retrieve(cold, missing).status == "missing"


def test_append_index_agrees_with_rebuild_and_history_is_immutable(nets):
    _, bank = nets
    state = None
    for n in range(36):
        past = state
        state = heard(bank, state, obs(place=f"余水路{n}号楼"), 101 + n // 6)
        fresh = index(replace(state, postings=None))
        for cell in state.rows[-1].indexed:
            mark = bits(cell.address)
            assert state.postings.sketches[-1] & mark == mark
        assert fresh.postings.sketches == state.postings.sketches
        assert fresh.postings.receipts == state.postings.receipts
        assert fresh.postings.lists == state.postings.lists
        if past:
            assert len(past.postings.sketches) == n
            assert len(state.postings.sketches) == n + 1
            assert all(i < n for cells in past.postings.values() for i in cells)


def test_damaged_sketch_cannot_hide_a_competing_witness(nets):
    _, bank = nets
    state = heard(bank, None, obs())
    state = heard(bank, state, obs(meal="素鸡卷"))
    request = focus(bank, state)
    corrupted = replace(state.postings, sketches=(state.postings.sketches[0], 0))
    scans = []
    outcome, _ = walk(bank, replace(state, postings=corrupted), request, scans=scans)
    assert scans and all(item.integrity == "damaged" for item in scans)
    assert outcome.status == "missing" and not outcome.value and not outcome.sources
    for bad in (-1, 2000, "1", None):
        key = request.anchors[0].address
        changed = replace(state.postings, lists={key: (0, bad)})
        assert changed.inspect(key, 0) == ((), 2, "damaged")


def test_independently_confirmed_date_cannot_become_a_habit():
    from types import SimpleNamespace

    from natlife.trace_context_dialogue import dated_conflict

    frame = Reading("query", "food", 5, 2, 0, ("", "山桐路", "", "", ""), 0.99, ())
    old = SimpleNamespace(read=lambda text: frame)
    clue = Focus("food", (), 23, 70231, True)
    assert dated_conflict(SimpleNamespace(reader=old, clause=old), "", clue)
    undated = SimpleNamespace(read=lambda text: replace(frame, days_ago=-1))
    assert not dated_conflict(SimpleNamespace(reader=old, clause=undated), "", clue)
    assert not dated_conflict(SimpleNamespace(reader=undated, clause=undated), "", clue)
    assert not dated_conflict(
        SimpleNamespace(reader=old, clause=old), "", replace(clue, habit=False)
    )


def test_frequent_unrelated_dates_do_not_overwrite_a_rare_condition():
    seq = []
    for day in range(39):
        label = "rare" if day in (0, 2, 4) else "routine"
        seq.append(Witness(day, day + 1, 0.99, 0.5, (day + 1,), ((label, (day + 1,)),)))
    paths = list(sequences(seq))
    assert max(map(len, paths)) == 12
    assert (0, 2, 4) in {tuple(x.day for x in path) for path in paths}
    assert all(len({x.day for x in path}) == len(path) for path in paths)


def test_category_read_keeps_a_class_separate_from_an_explicit_dish():
    from types import SimpleNamespace

    from natlife.trace_context_dialogue import class_conflict

    frame = SimpleNamespace(act="ask", target="person", reliable=True, food="soup")
    bank = SimpleNamespace(verify=SimpleNamespace(infer=lambda text: frame))
    q = Focus("person", (SimpleNamespace(field="food"),), 23, 70231)
    assert class_conflict(bank, "", q)
    assert not class_conflict(bank, "", replace(q, target="place"))
    assert not class_conflict(bank, "", replace(q, habit=True))
    frame.food = "exact"
    assert not class_conflict(bank, "", q)
    frame.food = "soup"
    frame.reliable = False
    assert not class_conflict(bank, "", q)


def test_proposed_edit_binds_to_live_prior_and_existing_observation(nets, monkeypatch):
    from types import SimpleNamespace

    from natlife.trace_context_repair import Edit, correction

    _, net = nets
    initial = heard(net, None, obs())
    chosen = Edit("food", "豆花", "紫薯酥", 0.99)
    monkeypatch.setattr(
        net, "edit_reader", SimpleNamespace(read=lambda text: chosen), raising=False
    )
    assert correction(net, None, "proposal", 100, 1) is None
    assert correction(net, initial, "proposal", 101, 2) is None
    assert correction(net, initial, "proposal", 100, 4) is None
    viewed = replace(initial, previous=0, focus=focus(net, initial))
    assert correction(net, viewed, "proposal", 100, 2) is None
    applied, result = correction(net, initial, "proposal", 100, 2)
    assert result.status == "amend" and result.displaced == (1,)
    new = applied.rows[-1].get("food")
    assert net.decode(new) == "紫薯酥" and new.witnesses == (2,) and new.old == (1,)
    assert net.decode(initial.rows[-1].get("food")) == "豆花"
    assert applied.rows[-1].get("person") is initial.rows[-1].get("person")
    mismatched, event = correction(net, applied, "proposal", 100, 3)
    assert event is None and mismatched.rows is applied.rows
    chosen = Edit("feeling", "", "难过", 0.99)
    assert correction(net, initial, "proposal", 100, 2) is None


def test_forgetting_or_unavailability_cannot_edit_the_previous_profile(nets, monkeypatch):
    from types import SimpleNamespace

    from natlife.trace_context_repair import hear

    def forbidden(_):
        raise AssertionError("attempted to edit an unavailable profile")

    _, net = nets
    prior = heard(net, None, obs())
    monkeypatch.setattr(net, "edit_reader", SimpleNamespace(read=forbidden), raising=False)
    silent, reply = hear(net, prior, "无关文字", 100, 2, available=False)
    assert reply is None and silent.rows is prior.rows and silent.previous == 0
    fresh, _ = hear(net, prior, "无关文字", 100, 2, forget=True)
    assert (not fresh or all(x.turn > 1 for x in fresh.rows)) and prior.rows
