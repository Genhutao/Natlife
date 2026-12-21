from random import Random

import torch

from natlife.anchor_data import scene
from natlife.anchor_model import AnchorReader
from natlife.anchor_train import objectives
from natlife.fact_train import batch
from natlife.timeline import decode


def test_paths_are_supported_before_asking():
    rng = Random(440001)
    for i in range(300):
        row = scene(rng)
        assert len(row.anchors) == len(row.turns) * 2
        spans = [(t, row.turns[t][l:r]) for t, l, r in row.anchors]
        assert all(len(s) > 0 for t, s in spans)
        assert all(s in row.anchors for s in row.answers)
        assert all(0 <= j < len(row.turns) for j in row.related)
        if row.via:
            t, a, b = row.via
            middle = row.turns[t][a:b]
            assert row.via in row.anchors and row.related == (t,)
            if row.answers:
                assert (row.answers[0][0], middle) in spans
                assert t != row.answers[0][0]
        else:
            assert len(row.related) == 3
            assert row.answers[0][0] == row.related[0 if row.family == "earlier" else -1]
        x, q, lag, y, position, length = batch([row])
        if row.answers:
            t, a, b = row.answers[0]
            j = position[0, 0]
            assert decode(x.flatten()[j : j + length[0, 0] + 1].tolist()) == row.turns[t][a:b]


def test_compressed_and_full_reads_have_finite_gradients():
    rng = Random(55124)
    model = AnchorReader()
    for path in (True, False):
        rows = [scene(rng, 4, path) for i in range(9)]
        for shrink in (True, False):
            model.zero_grad(set_to_none=True)
            loss, summary = objectives(model, rows, True, rng, shrink)
            assert torch.isfinite(loss)
            loss.backward()
            for portion in (model.salience, model.relative, model.bind, model.location):
                magnitude = sum(p.grad.abs().sum() for p in portion.parameters())
                assert torch.isfinite(magnitude) and magnitude > 0
            assert summary["count"] == len(rows)


def test_address_invariance_to_absolute_shift_and_padding():
    rng = Random(988101)
    rows = [scene(rng, 3, False), scene(rng, 5, True)]
    x, q, d, *_ = batch(rows)
    net = AnchorReader().eval()
    first = net(x, q, d)
    later = net(x, q, d + 80)
    torch.testing.assert_close(first.address, later.address)
    assert (first.address[0, len(rows[0].turns) :] < -1e3).all()
    erased = net(x, q, d, ablate="address")
    assert not torch.equal(first.start, erased.start)
