from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from natlife.day_memory import (
    MAX_REFERENCES,
    DayMemory,
    History,
    TracedPattern,
    statistics,
)
from natlife.native_pattern import Evidence
from natlife.native_plastic import DIM, GROUP, UNITS, pack
from natlife.native_trace import STEPS, WRITE_SCALE


class Matrix:
    def __init__(self):
        self.W1_init = torch.zeros(DIM, GROUP * UNITS)
        self.W2_init = torch.zeros(GROUP * UNITS, DIM)
        self.live_W1 = self.W1_init.clone()
        self.live_W2 = self.W2_init.clone()

    def sync_live_from_init(self):
        self.live_W1.copy_(self.W1_init)
        self.live_W2.copy_(self.W2_init)


@pytest.fixture
def model():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(912)
        fw = SimpleNamespace(model=SimpleNamespace(blocks=[SimpleNamespace(memory=Matrix())]))
        yield TracedPattern(fw, None, Evidence().eval())
    finally:
        torch.random.set_rng_state(state)
        torch.set_num_threads(old)


def observation():
    return (
        F.normalize(torch.randn(2, DIM), dim=1).unbind(),
        WRITE_SCALE * pack(F.normalize(torch.randn(STEPS, DIM), dim=1)),
    )


def test_snapshot_is_sparse_and_labels_never_enter_the_address(model):
    (key, stamp), v = observation()
    model.observe(key, stamp, v, 1.0, "event")
    h = model.freeze(None, 100, 1)
    assert statistics(h) == dict(blocks=1, dates=1, parameters=2 * GROUP * DIM, supported=0)
    restored = History.unpack(h.packed(), 100, 1)
    assert restored.first.data_ptr() != h.first.data_ptr()
    model.reset()
    assert not torch.count_nonzero(model.memory.live_W1)
    model.reopen(restored)
    before = model.snapshot()
    model.reopen(replace(restored, references=((),)))
    assert all(torch.equal(a, model.snapshot()[k]) for k, a in before.items())
    assert torch.allclose(model.value(h.indices[0]), v)
    model.reopen(None)
    assert model.freeze(None, 101) is None


def test_only_distinct_days_add_witnesses_and_address_reuse_clears_provenance(model):
    (key, stamp), v = observation()
    h = None
    for t in range(1, 2 * MAX_REFERENCES + 6):
        model.reopen(h)
        model.observe(key, stamp, v, 1.0, "event")
        h = model.freeze(h, 100 + (t - 1) // 2, t)
        assert len(h.references[0]) == min(MAX_REFERENCES, (t + 1) // 2)
        assert h.references[0][-1][1] == t
    assert h.metrics()["supported"] == 1
    model.reopen(h)
    model.observe(key, stamp, v, 1.0, "replace")
    new = model.freeze(h, 140, 102)
    assert h.indices == new.indices and new.references == (((140, 102),),)
    assert new.metrics()["supported"] == 0


def test_withdrawing_one_value_preserves_sibling_and_unrelated_address(model):
    (key, stamp), a = observation()
    (other, _), b = observation()
    h = None
    for t, (cue, value) in enumerate(((key, a), (key, b), (other, b)), 1):
        model.reopen(h)
        model.observe(cue, stamp, value, 1.0, "event")
        h = model.freeze(h, 60, t)
    assert len(h.indices) == 3
    model.reopen(h)
    assert model.revoke(key, b) == 1
    assert model.revoke(key, b) == 0
    out = model.freeze(h, 60)
    assert out.references == (((60, 1),), ((60, 3),))
    assert not model.forget_source(out, 2)
    assert model.forget_source(out, 1)
    remaining = model.freeze(out, 61)
    assert remaining.references == (((60, 3),),)


@pytest.mark.parametrize(
    "bad", ["future", "index", "repeat", "float", "nan", "date", "turn", "negative", "dup", "order"]
)
def test_reject_damaged_blocks_and_future_or_repeated_sources(bad):
    x = torch.zeros(2, GROUP, DIM)
    h = History(13, (0, 3), x, x, (((11, 1),), ((13, 4),)))
    if bad == "nan":
        x[1, 0, 0] = torch.nan
    elif bad == "float":
        h = replace(h, second=x.double())
    elif bad == "future":
        h = replace(h, day=15)
    elif bad == "index":
        h = replace(h, indices=(0, UNITS))
    elif bad == "repeat":
        h = replace(h, indices=(2, 2))
    elif bad == "negative":
        h = replace(h, indices=(-1, 3))
    elif bad == "date":
        h = replace(h, references=((), ((14, 1),)))
    elif bad == "turn":
        h = replace(h, references=((), ((12, 5),)))
    elif bad == "dup":
        h = replace(h, references=(((11, 1),), ((13, 1),)))
    elif bad == "order":
        h = replace(h, references=((), ((13, 2), (13, 4))))
    with pytest.raises(ValueError):
        History.unpack(h.packed(), 13, 4)


def test_reader_lease_resets_after_exception_and_never_rolls_back_time(monkeypatch, model):
    (key, stamp), v = observation()
    model.observe(key, stamp, v, 1.0, "event")
    today = date(2025, 4, 17)
    h = model.freeze(None, today.toordinal(), 1)
    model.reset()

    def error(*_):
        assert torch.count_nonzero(model.memory.live_W1)
        raise RuntimeError("failed generation")

    reader = DayMemory(model)
    monkeypatch.setattr(reader, "_step", error)
    assert reader.turn(h, "问句", today - timedelta(days=1), 2)[0] is h
    with pytest.raises(RuntimeError):
        reader.turn(h, "问句", today, 2)
    assert not torch.count_nonzero(model.memory.live_W1)
    assert not torch.count_nonzero(model.memory.live_W2)
    assert statistics(None)["dates"] == 0
