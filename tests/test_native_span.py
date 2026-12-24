"""Scope is learned on the current event, before any address is updated."""

from random import Random
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from natlife.native_coupled import Coupled
from natlife.native_span import AssertionScope, Proposal, Scoped
from natlife.native_span_course import sample
from natlife.native_span_diagnostics import scenes
from natlife.native_trace import WIDTH, Mixer


@pytest.mark.parametrize(
    "decision,start,end,output",
    [
        ("unchanged", -1, 0, "先猜甲，确认乙"),
        ("selected", 4, 7, "确认乙"),
        ("unsupported", 4, 7, ""),
        ("selected", 3, 3, ""),
        ("selected", -1, 7, ""),
        ("selected", 0, 8, ""),
    ],
)
def test_observation_does_not_fall_back_to_superseded_material(
    monkeypatch, decision, start, end, output
):
    move = Proposal(decision, 0.91, start, end)
    writes = []

    def write(rt, text):
        writes.append(text)
        return dict(fields=["where"], status="positive")

    monkeypatch.setattr(Coupled, "write", write)
    monkeypatch.setattr("natlife.native_span.batch", lambda tok, texts: texts)
    rt = object.__new__(Scoped)
    rt.fw = SimpleNamespace(tokenizer=None)
    rt.scope = SimpleNamespace(select=lambda item: move)
    receipt = Scoped.write(rt, "先猜甲，确认乙")
    assert writes == ([output] if output else [])
    if not output:
        assert receipt["fields"] == [] and not receipt["update"]
    assert receipt["selection"] == decision


def test_scope_masks_padding_and_uses_joint_gradients():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49)
        prior = SimpleNamespace(
            features=torch.randn(9, WIDTH),
            null=nn.Parameter(torch.randn(WIDTH)),
            input=nn.Linear(2 * WIDTH, WIDTH),
            mixers=nn.ModuleList([Mixer(1)]),
            norm=nn.LayerNorm(WIDTH),
            pool=nn.Linear(WIDTH, 4),
            reduce=nn.Linear(4 * WIDTH, WIDTH),
        )
        net = AssertionScope(prior).eval()
        pos = torch.tensor([[0, 1, 2, 3, 0, 0], [0, 3, 2, 1, 2, 4]])

        def scores(p):
            return net(SimpleNamespace(parts=p.unsqueeze(-1), context=p))

        route, left, right, inside = scores(pos)
        for full, short in zip((route, left, right, inside), scores(pos[:1, :4]), strict=True):
            torch.testing.assert_close(full[0, : short.shape[1]], short[0], rtol=1e-4, atol=2e-6)
        for x in [left, right]:
            assert x[0, 4:].softmax(0).isfinite().all()
            assert not x[0].softmax(0)[4:].any()
        (route.mean() + left[:, 1].mean() + right[:, 2].mean() + inside[:, 1:3].mean()).backward()
        for m in (net.position, net.pointer, net.route[0], net.input):
            assert m.weight.grad.abs().sum() > 0
        assert prior.input.weight.grad is None
        assert "features" not in net.state_dict()


def test_endpoints_are_inclusive_one_based_even_with_quotes():
    rng = Random(599)
    routes = set()
    for _ in range(35):
        for s, r, left, right in sample(rng):
            routes.add(r)
            if r == 1:
                assert 1 <= left <= right <= len(s)
                assert Proposal("selected", 1, left - 1, right).select(s) == s[left - 1 : right]
            else:
                assert left == right == 0
    assert routes == {0, 1, 2}


def test_probe_permutation_changes_only_location_assignment():
    rows = {(i, k, mode): items for i, k, mode, items in scenes()}
    for (i, k, mode), items in rows.items():
        other = rows[i, 1 - k, mode]
        assert items[0][2] != items[1][2]
        for (_, q, obj, where, foil), (_, q2, obj2, w2, f2) in zip(items, other, strict=True):
            assert where != foil
            assert (q, obj, where, foil) == (q2, obj2, f2, w2)
