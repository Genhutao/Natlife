"""Test fast/slow associations with lightweight tensors and no private model."""

from random import Random
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn.functional import normalize

import natlife.native_plastic as plastic
from natlife.native_balance_cases import trials, unreal
from natlife.native_balance_fit import situations
from natlife.native_plastic import (
    BASIS,
    CHANNELS,
    DIM,
    FLOOR,
    GROUP,
    MARGIN,
    STEPS,
    UNITS,
    Match,
    Plastic,
    agreement,
    decay,
    interference,
    pack,
    potentiate,
    unpack,
)
from natlife.native_trace import FIELDS, WRITE_SCALE
from natlife.native_trace_fit import labels


class Cells:
    def __init__(self):
        gen = torch.Generator().manual_seed(403)
        self.W1_init = torch.randn((DIM, 1024), generator=gen) * 0.015
        self.W2_init = torch.randn((1024, DIM), generator=gen) * 0.015
        self.sync_live_from_init()

    def sync_live_from_init(self):
        self.live_W1 = self.W1_init.clone()
        self.live_W2 = self.W2_init.clone()


class Encoder:
    """Incoming values and cues are independent synthetic vectors."""

    def __init__(self):
        self.markers = torch.eye(DIM)[:STEPS]
        self.lift = torch.eye(DIM)

    def __call__(self, item):
        key, contents, role = item
        intent = torch.zeros(1, 3)
        intent[0, role] = 24
        fields = torch.zeros(1, 2, len(FIELDS))
        fields[0, 0, 1] = 24
        fields[0, 1, 0] = 24
        return NS(cue=key[None, None], role=intent, field=fields, spans=None)

    def values(self, item, spans, positions):
        return item[1][None, None]


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(plastic, "batch", lambda tok, xs: xs[0])
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    fw = NS(model=NS(blocks=[NS(memory=Cells())]), tokenizer=None)
    gen = torch.Generator().manual_seed(542)
    cue = normalize(torch.randn(DIM, generator=gen), dim=0)
    values = normalize(torch.randn(STEPS, DIM, generator=gen), dim=-1)
    try:
        yield Plastic(fw, Encoder()), cue, values
    finally:
        torch.set_num_threads(before)


def test_projection_and_one_token_contradiction(backend):
    rt, key, values = backend
    assert UNITS * GROUP == 1024 and CHANNELS * STEPS <= GROUP * DIM
    assert torch.equal(BASIS.T @ BASIS, torch.eye(GROUP))
    assert torch.allclose(
        unpack(pack(values)), values[:, :CHANNELS] * (DIM / CHANNELS) ** 0.5, atol=1e-6
    )
    changed = values.clone()
    changed[-1].neg_()
    # Overall cosine similarity cannot prove that every token agrees.
    assert agreement(pack(values) * WRITE_SCALE, pack(changed) * WRITE_SCALE) < -0.99
    assert agreement(pack(values) * WRITE_SCALE, pack(values) * WRITE_SCALE) > 0.9999


def test_only_native_tensors_and_no_learning_from_questions(backend):
    rt, key, values = backend
    q = (key, None, 1)
    rt.write((key, values, 2))
    state = rt.snapshot()
    assert set(state) == {"live_W1", "live_W2"}
    assert rt.read(q).active
    assert not rt.write(q)["writes"]
    assert not rt.write((key, None, 0))["writes"]
    assert all(torch.equal(v, state[k]) for k, v in rt.snapshot().items())
    rt.reset()
    assert not rt.read(q).active
    rt.restore(state)
    assert rt.read(q).active
    assert torch.allclose(rt.read(q).states[:, :CHANNELS], unpack(pack(values)), atol=2e-6)
    assert not rt.read((-key, None, 1)).active


def test_repetition_requires_spacing_for_retention(backend):
    rt, key, values = backend
    for gap in (0, 1):
        rt.reset()
        for _ in range(4):
            rt.advance(gap)
            rt.write((key, values, 2))
        record = rt.read((key, None, 1))
        assert record.active
        assert (record.consolidation > 0.6) == bool(gap)
        rt.advance(24)
        assert rt.read((key, None, 1)).active == bool(gap)
        rt.advance(180)
        assert not rt.read((key, None, 1)).active
        assert torch.equal(rt.memory.W1_init, rt.memory.live_W1)
        assert torch.equal(rt.memory.W2_init, rt.memory.live_W2)


def test_evidence_change_overwrites_and_resets_old_support(backend):
    rt, key, values = backend
    for i in range(4):
        if i:
            rt.advance(1)
        rt.write((key, values, 2))
    changed = values.clone()
    changed[-1].neg_()
    result = rt.write((key, changed, 2))["writes"][0]
    assert result["reused"] and result["conflict"] and result["slow"] == 0.0
    assert result["fast"] > 1.0
    assert torch.allclose(rt.read((key, None, 1)).states[:, :CHANNELS], unpack(pack(changed)), atol=2e-6)
    rt.advance(4)
    assert rt.read((key, None, 1)).active
    rt.advance(20)
    assert not rt.read((key, None, 1)).active


def test_protection_and_interference_are_distinct():
    fast, slow = interference(torch.ones(2), torch.ones(2), torch.tensor([0.0, 0.7]))
    assert fast[1] < fast[0] < slow[1] < slow[0] < 1.0
    assert potentiate(1.0, 0.0, True, 1.0, 1.0) == (1.0, 0.0)
    assert potentiate(1.0, 0.0, False, 1.0, 1.0)[1] > 0.0
    assert potentiate(1.0, 0.9, False, 1.0, 0.2) == (1.0, 0.0)
    assert not Match(None, MARGIN - 0.01, 1, "where", 1.0, 0.0).active
    assert not Match(None, 1, 0.2, "where", 1.0, 0.0).active
    assert not Match(None, 1, 1, "where", FLOOR - 0.01, 0.0).active
    for d in (-1, 2.1, True):
        with pytest.raises(ValueError):
            decay(1.0, 1.0, d)


def test_teaching_and_temporal_design():
    r = Random(176)
    for _ in range(400):
        items = list(situations(r))
        assert len(items) == 5
        for i, (event, q) in enumerate(items):
            assert labels(event)[0] == (2 if i < 2 else 0)
            assert labels(q)[0] == (1 if i < 2 else 0)
            if i < 2:
                assert event[1][0][:3] == q[1][0][:3]
                assert event[1][0][-1] not in q[0]
    examples = list(trials())
    assert len(examples) == len({r[0] for r in examples}) == 288
    assert all(r[1] != r[2] for r in examples)
    assert len(list(unreal())) == 72
