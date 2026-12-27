"""Synthetic diagnostics for the training-only reliability experiment."""

import pytest
import torch

from natlife.program_align_risk import (
    WIDTH,
    calibrate,
    evidence,
    measure,
    partitions,
)


def test_disjoint_prior_exclusion_and_family_folds():
    order = list(range(18))
    groups = [set(range(i, 18, 3)) for i in range(3)]
    retained = partitions(order, 6, groups, (3, 2, 4))
    assert retained == [[6, 9, 12], [7, 10], [8, 11, 14, 17]]
    with pytest.raises(ValueError, match="fold overlap"):
        partitions(order, 6, [groups[0] | {1}, *groups[1:]], (1, 1, 1))
    with pytest.raises(ValueError, match="unused"):
        partitions(order, 14, groups, (3, 1, 1))


def test_evidence_does_not_read_future_prefix_or_gold_labels():
    torch.manual_seed(3)
    states = torch.randint(0, 4, (2, 9, 11))
    scores = torch.randn(2, 9, 6)
    draft = torch.randint(0, 5, (2, 5, 5))
    full = evidence(scores, draft, states)
    shorter = evidence(scores[:, :4], draft, states[:, :4])
    assert full[0].size(-1) == WIDTH
    assert torch.isfinite(full[0]).all()
    for a, b in zip(full, shorter, strict=True):
        torch.testing.assert_close(a[:, :4], b)
    padded = torch.nn.functional.pad(draft, (0, 0, 0, 3))
    extra = torch.nn.functional.pad(scores, (0, 3), value=-torch.inf)
    longer = evidence(extra, padded, states)
    for a, b in zip(full, longer, strict=True):
        torch.testing.assert_close(a, b)


def test_calibration_controls_and_retention():
    pairs = [
        (torch.tensor([0.1, 0.4, 0.7, 0.9]), torch.tensor([False, True, True, True])),
        (torch.tensor([0.2, 0.3, 0.6, 0.8]), torch.tensor([False, True, True, True])),
    ]
    threshold = calibrate(pairs, keep=0.9)
    assert threshold == pytest.approx(0.3)
    p, right = pairs[1]
    row = measure(p, right, torch.tensor([False, True, False, False]), threshold)
    assert row["right"] == row["right_retained"] == 3
    assert row["wrong"] == 1 and row["wrong_retained"] == 0
    assert row["right_shifted_retained"] == 1
    with pytest.raises(ValueError):
        calibrate([(p, torch.zeros_like(right))])
