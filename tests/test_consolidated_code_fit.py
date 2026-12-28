"""Paper-adapted LR and Reptile primitives are isolated and resumable."""
from math import cos, pi, sqrt
from types import SimpleNamespace

import pytest
import torch

from natlife.consolidated_code_fit import (
    MATERIALS, anchor_params, lr_multiplier, meta_diagnostics, reconcile, set_lr, validate,
)
from natlife.paper_fit import fit as personal_fit


def test_lr_rewarms_then_cosine_redecays_over_fixed_budget():
    total, warmup, floor = 7900, 0.05, 0.05
    warm = int(round(total * warmup))
    assert lr_multiplier(1, total, warmup, floor) == pytest.approx(floor + (1 - floor) / warm)
    assert lr_multiplier(warm, total, warmup, floor) == pytest.approx(1.0)
    expected = floor + (1 - floor) * 0.5 * (1 + cos(pi * (warm + 1 - warm) / (total - warm)))
    assert lr_multiplier(warm + 1, total, warmup, floor) == pytest.approx(expected)
    assert lr_multiplier(total, total, warmup, floor) == pytest.approx(floor)
    with pytest.raises(ValueError):
        lr_multiplier(0, total, warmup, floor)
    with pytest.raises(ValueError):
        lr_multiplier(1, total, warmup, 0)


def test_lr_groups_keep_independent_base_rates():
    opt = SimpleNamespace(param_groups=[{"lr": 0.0}, {"lr": 0.0}, {"lr": 0.0}])
    rates = dict(write=9e-5, read=12e-6, general=4e-6)
    set_lr(opt, tuple(rates), rates, 0.25)
    assert [g["lr"] for g in opt.param_groups] == [2.25e-5, 3e-6, 1e-6]
    with pytest.raises(ValueError):
        set_lr(opt, tuple(rates), rates, 0)


def test_reptile_reconciliation_matches_anchor_plus_rate_delta():
    params = [torch.tensor([10.0, -2.0]), torch.tensor([[4.0]])]
    anchor = [torch.zeros(2), torch.tensor([[1.0]])]
    distance = reconcile(params, anchor, 0.1)
    assert distance == pytest.approx(sqrt(113.0), rel=1e-6)
    torch.testing.assert_close(params[0], torch.tensor([1.0, -0.2]))
    torch.testing.assert_close(params[1], torch.tensor([[1.3]]))
    saved = anchor_params(params)
    torch.testing.assert_close(saved[0], params[0])
    assert saved[0].data_ptr() != params[0].data_ptr()
    before = [p.clone() for p in params]
    assert reconcile(params, anchor, 0.0) > 0
    for p, old in zip(params, before):
        torch.testing.assert_close(p, old)


def test_reptile_rejects_drift_and_bad_rate():
    with pytest.raises(ValueError):
        reconcile([torch.zeros(2)], [torch.zeros(3)], 0.1)
    with pytest.raises(ValueError):
        reconcile([torch.zeros(2)], [torch.zeros(2)], 1.1)


def test_durable_checkpoints_align_with_meta_updates():
    validate(rank=400, threads=8, interval=100, meta_every=100, meta_rate=0.1,
             warmup=0.05, floor=0.05, stop=0)
    validate(rank=400, threads=8, interval=100, meta_every=100, meta_rate=0.0,
             warmup=0.05, floor=0.05, stop=0)
    validate(rank=400, threads=8, interval=100, meta_every=100, meta_rate=0.0,
             warmup=0.05, floor=0.05, stop=150)
    with pytest.raises(ValueError):
        validate(rank=400, threads=8, interval=100, meta_every=500, meta_rate=0.1,
                 warmup=0.05, floor=0.05, stop=0)
    with pytest.raises(ValueError):
        validate(rank=400, threads=8, interval=100, meta_every=100, meta_rate=0.1,
                 warmup=0.05, floor=0.05, stop=150)
    assert "consolidated_code_fit.py" in MATERIALS and "sleep_course.py" in MATERIALS


def test_personal_experience_uses_checked_paper_consolidation():
    import natlife.experience as experience

    assert experience.fit is personal_fit
    with pytest.raises(ValueError):
        personal_fit("unused", "unused", epochs=0)
    with pytest.raises(ValueError):
        personal_fit("unused", "unused", meta_rate=-0.1)



def test_meta_diagnostics_summarizes_without_parameters():
    trace = [dict(kind="language"), dict(kind="code", mer=dict(step=100, rate=.1, lr=3e-5, distance=2.0)),
             dict(kind="language", mer=dict(step=200, rate=.1, lr=1e-5, distance=4.0))]
    report = meta_diagnostics(trace)
    assert report["count"] == 2 and report["last"]["step"] == 200
    assert report["max_distance"] == 4.0 and report["mean_distance"] == 3.0
    assert meta_diagnostics([]) == dict(count=0, last=None, max_distance=0.0, mean_distance=0.0)
