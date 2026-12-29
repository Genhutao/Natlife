from datetime import date, timedelta
from types import SimpleNamespace

import pytest
import torch

from natlife.growth_session import Acquired, Attention, Cue
from natlife.online_correction import Adaptation
from natlife.profile_store import LIMIT, Profiles, install, pack


def fresh():
    return SimpleNamespace(
        turn=0,
        impressions=None,
        calendar=SimpleNamespace(state=None),
        cue=None,
        concepts=SimpleNamespace(state=None, turn=0),
        concept_sources=(),
        adaptation=Adaptation(torch.empty(0, 2), torch.empty(0, 3)),
        acquired=Acquired(),
    )


def test_profile_reconnect_keeps_history_but_not_pending_speech(tmp_path):
    day = date(2026, 5, 3)
    store = Profiles(tmp_path, "a")
    try:
        c = fresh()
        first, _ = store.load("", c, day)
        other, _ = store.load("", fresh(), day)
        assert first.handle != other.handle
        c.turn = 3
        c.acquired = Acquired(
            attention=Attention(candidate=Cue((24,), "where", 3, day.toordinal())),
            tastes=((day.toordinal(), 1, 2),),
            preferences=(("吃锅贴", True, day.toordinal(), 2),),
        )
        c.adaptation = Adaptation(torch.ones(1, 2), torch.ones(1, 3))
        p = store.save(first, c, day)
        with pytest.raises(ValueError):
            store.save(first, fresh(), day)
        with pytest.raises(ValueError):
            store.remove(first)
        resumed = fresh()
        restored, stamp = store.load(p.handle, resumed, day - timedelta(days=1))
        assert stamp == day and restored == p and resumed.turn == 3
        assert resumed.acquired.attention == Attention()
        assert resumed.acquired.tastes == c.acquired.tastes
        assert resumed.acquired.preferences == c.acquired.preferences
        assert torch.equal(resumed.adaptation.delta, c.adaptation.delta)
        assert store.load(p.handle, fresh(), day + timedelta(days=2))[1] == day + timedelta(days=2)
        isolated = fresh()
        store.load(other.handle, isolated, day)
        assert isolated.turn == 0 and isolated.acquired.tastes == ()
        different = Profiles(tmp_path, "b")
        try:
            with pytest.raises(ValueError):
                different.load(p.handle, fresh(), day)
        finally:
            different.close()
        store.remove(p)
        with pytest.raises(ValueError):
            store.load(p.handle, fresh(), day)
        with pytest.raises(ValueError):
            store.load("bad", fresh(), day)
    finally:
        store.close()


def test_profile_rejects_out_of_bounds_values():
    now = date.today()
    with pytest.raises(ValueError):
        install(fresh(), b"0" * (LIMIT + 1), now)
    c = fresh()
    c.turn = 2
    c.acquired = Acquired(tastes=((now.toordinal() + 1, 0, 1),))
    with pytest.raises(ValueError):
        install(fresh(), pack(c, now), now)
    bad = fresh()
    bad.acquired = Acquired(preferences=(("吃锅贴", "yes", now.toordinal(), 1),))
    with pytest.raises(ValueError):
        install(fresh(), pack(bad, now), now)


def test_profile_reload_keeps_cross_day_binding_weight_without_text(tmp_path):
    from dataclasses import replace

    from natlife.binding_eval import new_graph
    from natlife.growth_language import Reading
    from natlife.growth_memory import Experience, codes
    from natlife.imprint import Imprint

    graph = new_graph()
    graph.imprint = Imprint.load()
    when = date(2026, 5, 10)
    state = Experience()
    for turn, offset in enumerate((0, 1, 2), 1):
        state = graph.record(
            state, Reading("trait", "阿澈", "沉静", 0.985, 0.31), when.toordinal() + offset, turn
        )
    assert state.bindings and not state.drafts
    store = Profiles(tmp_path, "a")
    try:
        c = fresh()
        c.acquired = Acquired(memory=state)
        c.turn = 3
        profile, _ = store.load("", fresh(), when)
        saved = store.save(profile, c, when + timedelta(days=2))
        resumed = fresh()
        _, stamp = store.load(saved.handle, resumed, when + timedelta(days=2))
        assert stamp == when + timedelta(days=2)
        assert len(resumed.acquired.memory.bindings) == 1
        torch.testing.assert_close(
            resumed.acquired.memory.bindings[0].matrix, state.bindings[0].matrix
        )
        found = graph.query(resumed.acquired.memory, codes("阿澈"), "property", when.toordinal() + 2)
        assert found.settled and found.value == "沉静"
        zero = replace(
            resumed.acquired.memory.bindings[0],
            matrix=resumed.acquired.memory.bindings[0].matrix * 0,
        )
        blank = replace(resumed.acquired.memory, bindings=(zero,))
        assert not graph.query(blank, codes("阿澈"), "property", when.toordinal() + 2).value
        # Profile payload is numeric; the semantic text is not stored alongside the weights.
        payload = pack(resumed, when + timedelta(days=2))
        assert "沉静".encode("utf-8") not in payload
        assert "沉静" not in repr(resumed.acquired.memory.bindings)
    finally:
        store.close()
