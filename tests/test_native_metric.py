"""Synthetic unit tests, independent of private checkpoints and free generation."""

import json
from random import Random
from types import SimpleNamespace as NS

import pytest
import torch
from torch.nn.functional import normalize

import natlife.native_plastic as plastic
from natlife.native_metric import Learned, Metric
from natlife.native_metric_cases import cases, inputs
from natlife.native_metric_fit import SEALED, contrasts, corpus
from natlife.native_metric_probe import score
from natlife.native_trace import DIM, FIELDS, STEPS
from natlife.native_trace_fit import REPORT, ROOT, digest, fingerprint


@pytest.mark.parametrize("rank", (0, 24))
def test_positive_symmetric_distance_and_scale(rank):
    gen = torch.Generator().manual_seed(32)
    m = Metric(rank)
    x, y = [torch.randn(9, DIM, generator=gen) for _ in range(2)]
    assert torch.equal(m(x, x), torch.ones(9))
    assert torch.allclose(m(x, y), m(y, x))
    assert torch.allclose(m(x * 3, y / 7), m(x, y))
    assert torch.all((m(x, y) > 0) & (m(x, y) < 1))
    assert torch.allclose(m(x, y[0]), m(x, y[0].expand_as(x)))
    m(x, y).sum().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in m.parameters())


def test_contrasts_expose_both_writes_and_reads():
    # Order is declaration, question for the same object, then the other pair.
    x, y, label = contrasts(torch.tensor([[[0], [1], [2], [3]], [[4], [5], [6], [7]]]))
    same = x[:, 0] // 2 == y[:, 0] // 2
    assert torch.equal(label, same)
    assert label.sum() == 4
    assert ((x[:, 0] % 2 == 0) & (y[:, 0] % 2 == 0) & ~label).sum() == 2
    assert (x[:, 0] // 4 == y[:, 0] // 4).all()


def test_frozen_pairs_and_disjoint_input_sets():
    assert digest(ROOT / "native_metric_cases.py") == SEALED
    data = list(cases())
    keys = {x[k] for x in data for k in ("x", "y")}
    assert len(data) == 24 and len(keys) == 48
    assert all(len({x["a"], x["b"], x["z"]}) == 3 for x in data)
    held = {fingerprint(t) for t in inputs()}
    assert len(held) == 216
    _, train = corpus(180, Random(77), held)
    _, dev = corpus(30, Random(77), held | train)
    assert len(train) == 720 and len(dev) == 120
    assert not train & held and not dev & (held | train)


def test_inactive_guess_does_not_count_as_supported():
    known = dict(expected="仓库", text="仓库。", grounded=False)
    rows = [
        known,
        dict(known, grounded=True),
        dict(known, text="北门", grounded=True),
        dict(known, expected=None),
        dict(known, expected=None, grounded=True),
    ]
    totals = score(rows)
    assert totals["exact"] == 2 and totals["supported"] == 1
    assert totals["false"] == 1 and totals["wrong_grounded"] == 1
    assert totals["ungrounded_text"] == {"仓库。": 1}


def test_training_inputs_unchanged():
    meta = json.loads((REPORT / "native_metric_v1.json").read_text(encoding="utf8"))
    assert all(digest(ROOT / n) == h for n, h in meta["sources"].items())
    assert not meta["test_overlap"] and not meta["validation_overlap"]
    assert meta["training"] == meta["draws"] * 4
    assert meta["comparison_pairs"] == meta["draws"] * 6


class Cells:
    def __init__(self):
        self.W1_init = torch.zeros(DIM, 1024)
        self.W2_init = torch.zeros(1024, DIM)
        self.sync_live_from_init()

    def sync_live_from_init(self):
        self.live_W1 = self.W1_init.clone()
        self.live_W2 = self.W2_init.clone()


class Encoder:
    def __init__(self):
        self.markers = torch.eye(DIM)[:STEPS]
        self.lift = torch.eye(DIM)

    def __call__(self, item):
        key, _, role = item
        field = torch.zeros(1, 2, len(FIELDS))
        field[0, 0, 1] = 25
        field[0, 1, 0] = 25
        op = torch.zeros(1, 3)
        op[0, role] = 25
        return NS(cue=key[None, None], role=op, field=field, spans=None)

    def values(self, item, spans, steps):
        return item[1][None, None]


def test_near_bindings_restore_and_fade_independently(monkeypatch):
    monkeypatch.setattr(plastic, "batch", lambda tok, xs: xs[0])
    fw = NS(model=NS(blocks=[NS(memory=Cells())]), tokenizer=None)
    base = NS(fw=fw, net=Encoder(), status=None, expression=None, alternative=None)
    metric = Metric(0)
    with torch.no_grad():
        metric.scale.fill_(2.0)
    model = Learned(base, metric)
    old = plastic.Plastic(fw, base.net)
    a, b = torch.eye(DIM)[:2]
    b = 0.85 * a + (1 - 0.85**2) ** 0.5 * b
    gen = torch.Generator().manual_seed(251)
    left, right, fixed = [normalize(torch.randn(STEPS, DIM, generator=gen), dim=-1) for _ in range(3)]

    def get(k):
        return plastic.Plastic.read(model, (k, None, 1))

    def put(k, v):
        return plastic.Plastic.write(model, (k, v, 2))["writes"][0]

    put(a, left)
    assert get(a).active
    assert old.read((b, None, 1)).active
    assert not get(b).active
    assert not put(b, right)["reused"]
    prior = model.snapshot()
    assert set(prior) == {"live_W1", "live_W2"}
    a0, b0 = get(a).states, get(b).states
    assert not torch.equal(a0, b0)
    assert put(a, fixed)["conflict"]
    assert not torch.equal(a0, get(a).states)
    assert torch.equal(b0, get(b).states)
    model.restore(prior)
    for _ in range(3):
        model.advance(1)
        put(b, right)
    model.advance(24)
    assert not get(a).active
    assert get(b).active and torch.equal(get(b).states, b0)
    model.restore(prior)
    assert torch.equal(get(a).states, a0) and torch.equal(get(b).states, b0)
