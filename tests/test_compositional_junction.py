"""Structural checks. Submitted source is never executed on the host."""

from collections import Counter

import pytest
import torch

from natlife.compositional_junction import (
    Edge,
    Slots,
    edges,
    fit,
    induce,
    prune,
    threshold,
)
from natlife.program_provenance import structural


def test_factorized_cut_round_trip_and_renaming():
    x = "def solve(items):\n    seq = sorted(items)\n    return sum(j for j in seq if j > 7)"
    y = "def solve(old):\n    newer = sorted(old)\n    return sum(j for j in newer if j > 7)"
    left, right = list(edges(x)), list(edges(y))
    assert left == right and len(left) == 1
    assert structural(x) == structural(left[0].materialize())


def test_shadowed_or_multiple_free_variables_block_join():
    assert not list(edges("def solve(xs):\n    q = sorted(xs)\n    return q[0] + len(xs)"))
    assert not list(
        edges("def solve(xs):\n    q = sorted(xs)\n    def f(q):\n        return q\n    return f(q)")
    )
    assert not list(edges("def solve(v):\n    if v:\n        q = sorted(v)\n    return len(q)"))
    assert not list(edges("def solve(v):\n    q = sorted(v)\n    return 1"))


def test_iterative_partner_pruning_prevents_memorized_route():
    shared = {Edge(a, b) for a in "ABC" for b in "123"}
    tails = {Edge("D", "1"), Edge("D", "2"), Edge("D", "4"), Edge("E", "4")}
    # The low-degree right endpoint is removed before D falls below three.
    assert prune(list(shared | tails) * 12, 3)[0] == shared
    assert not prune([Edge("a", "x")] * 99, 2)[0]
    with pytest.raises(ValueError):
        prune(list(shared), 1)
    resolved = induce({i: (e,) for i, e in enumerate(shared | tails)}, 3)
    assert Counter(resolved.values()) == Counter(shared)


def test_recombined_program_and_margin():
    samples = []
    for i, left in enumerate(("北方", "南方", "西方", "东方")):
        for j, right in enumerate(("甲方", "乙方", "丙方", "丁方")):
            if i == j:
                continue
            edge = Edge(f"def solve(x):\n    _flow_value = x + {i}", f"return _flow_value * {j}")
            samples.append((left + "对象。执行" + right + "操作", edge))
    model = fit(samples)
    ref = Edge("def solve(x):\n    _flow_value = x + 3", "return _flow_value * 3")
    assert ref not in [edge for _, edge in samples]
    ((code, margin),) = model.generate(["东方对象。执行丁方操作"])
    assert code == ref.materialize() and margin > 0
    model.gate = margin + 1
    assert next(model.generate(["东方对象。执行丁方操作"]))[0] is None
    assert isinstance(model, Slots)
    assert torch.isfinite(model.weights).all()


def test_gate_handles_ties_and_never_samples_holdout():
    cut = threshold([(0.2, False, False), (0.3, False, False), (0.3, True, False), (0.4, True, True)])
    assert 0.3 < cut < 0.4
    with pytest.raises(ValueError):
        threshold([(0.1, True, True)])
