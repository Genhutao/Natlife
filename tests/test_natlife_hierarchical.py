"""N2/Round-2 tests: hierarchical grouped router bounds miss-path selection."""

from __future__ import annotations

import torch
import pytest

from natlife.hierarchical import (
    NatlifeHierarchicalSparseConfig, NatlifeHierarchicalSparseFFN,
)
from natlife.model import NatlifeConfig, NatlifeModel
from natlife.sparse_core import NatlifeSparseConfig, NatlifeSparseFFN


def hffn(**overrides):
    torch.manual_seed(0)
    cfg = NatlifeHierarchicalSparseConfig(
        d_model=32, expert_hidden=48, shared_hidden=32,
        top_k=2, num_experts=8, num_groups=4, group_size=4, top_groups=1,
    )
    if overrides:
        cfg = NatlifeHierarchicalSparseConfig(**{**cfg.__dict__, **overrides})
    return NatlifeHierarchicalSparseFFN(cfg)


def hmodel():
    torch.manual_seed(0)
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=8, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="hierarchical", num_groups=4, group_size=4,
        top_groups=1,
    ))


def test_hierarchical_parameter_accounting_and_row_bound():
    m = hffn()
    g, s, tg = 4, 4, 1
    assert m.num_experts == 8 and m.num_promoted == 8
    assert m.active_expert_parameter_count() == (
        m.shared_parameter_count() + 2 * m.expert_parameter_count())
    assert m.active_router_parameter_count() == (g + tg * s) * (m.config.d_model + 1)
    assert m.total_router_parameter_count() == (g + m.capacity) * (m.config.d_model + 1)
    assert m.total_parameter_count() == (
        m.shared_parameter_count() + 8 * m.expert_parameter_count()
        + m.total_router_parameter_count())
    assert m.active_parameter_count() < m.total_parameter_count()
    # Round-robin group assignment: initial 8 -> 2 per group.
    groups = [m.group_of(e) for e in range(8)]
    assert groups == [0, 1, 2, 3, 0, 1, 2, 3]


def test_hierarchical_miss_path_reads_bounded_rows_and_only_selected_experts():
    m = hffn().eval()
    x = torch.randn(2, 6, 32)
    m.reset_stats()
    with torch.no_grad():
        out, aux = m(x)
    assert out.shape == x.shape and torch.isfinite(aux)
    assert m.last_route_source == "hierarchical"
    assert len(m.last_selected_groups) == 1
    assert len(m.last_candidates) == 2  # one group of 4 has 2 promoted at 8 experts
    assert m.last_router_rows_read == 4 + 2
    assert m.last_router_rows_read <= 4 + 1 * 4
    assert len(m.last_active_experts) == 2
    assert set(m.last_active_experts) == set(m.last_candidates)
    selected = set(m.last_active_experts)
    for i, expert in enumerate(m.experts):
        if i in selected:
            assert expert.call_count == 1
        else:
            assert expert.call_count == 0
    assert m.shared.call_count == 1


def test_hierarchical_growth_is_birth_inert_and_bounded_until_capacity():
    m = hffn().eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        before = m(x)[0]
    total0 = m.total_parameter_count()
    active0 = m.active_parameter_count()
    expert_active0 = m.active_expert_parameter_count()
    rows = []
    for target in (8, 12, 16):
        while m.num_experts < target:
            m.add_expert(zero_output=True)
        with torch.no_grad():
            out = m(x)[0]
            assert torch.allclose(before, out, atol=1e-7, rtol=1e-6)
            m(x)
        assert m.last_router_rows_read <= 4 + 1 * 4
        rows.append(m.last_router_rows_read)
        assert m.active_expert_parameter_count() == expert_active0
        assert m.active_parameter_count() == active0
        if target > 8:
            assert m.total_parameter_count() > total0
    # Inert growth does not change promoted routing/candidates at all.
    assert rows == [6, 6, 6]
    # After promotion, candidate count can grow within the fixed row bound.
    for e in range(8, 16):
        m.promote_expert(e)
    with torch.no_grad():
        m(x)
    assert m.last_router_rows_read == 8  # G=4 + S=4, still <= bound
    assert m.active_parameter_count() == active0
    # Capacity is explicit; a new level/limit is required beyond G*S.
    with pytest.raises(ValueError):
        m.add_expert()


def test_hierarchical_promotion_and_rollback():
    m = hffn().eval()
    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        base = m(x)[0]
    idx = m.add_expert(zero_output=True)
    with torch.no_grad():
        inert = m(x)[0]
    assert torch.allclose(base, inert, atol=1e-7, rtol=1e-6)
    m.promote_expert(idx)
    with torch.no_grad():
        promoted = m(x)[0]
    m.demote_expert(idx)
    with torch.no_grad():
        rolled = m(x)[0]
    assert torch.allclose(base, rolled, atol=1e-7, rtol=1e-6)
    # A zero-output promotion can still change top-k selection (same as flat).
    assert not torch.allclose(base, promoted, atol=1e-7, rtol=1e-6)


def test_hierarchical_habit_hint_reads_only_k_member_rows():
    m = hffn().eval()
    x = torch.randn(1, 1, 32)
    with torch.no_grad():
        first, _ = m(x)
    hint = m.last_top_idx[0].tolist()
    assert len(hint) == 2
    with torch.no_grad():
        second, _ = m(x, route_hint=hint)
    assert m.last_route_source == "habit_hint"
    assert m.last_router_rows_read == 2
    assert m.last_active_experts == sorted(hint)
    assert torch.allclose(first, second, atol=1e-7, rtol=1e-6)


def test_hierarchical_model_wiring_growth_cache_and_state():
    m = hmodel().eval()
    ids = torch.randint(0, 512, (2, 8))
    state = torch.randn(2, 24)
    with torch.no_grad():
        base = m(ids)["logits"]
        with_state = m(ids, state_vec=state)["logits"]
    assert torch.allclose(base, with_state, atol=1e-7, rtol=1e-6)  # zero-init adapter
    total0 = m.total_parameter_count()
    active0 = m.active_parameter_count()
    for _ in range(8):  # 8 -> 16 (capacity)
        m.add_expert_all_layers()
    with torch.no_grad():
        after = m(ids)["logits"]
    assert torch.allclose(base, after, atol=1e-6, rtol=1e-5)
    assert m.total_parameter_count() > total0
    assert m.active_parameter_count() == active0
    assert m.blocks[0].sparse.last_router_rows_read <= 8
    # Habit cache still works on the hierarchical model.
    single = torch.tensor([[7]])
    with torch.no_grad():
        m(single, route_cue="hier-cue")
        m(single, route_cue="hier-cue")
    assert m.last_route_info[0]["source"] == "habit_hint"
    assert m.last_route_info[0]["router_rows_read"] == 2


def test_hierarchical_vs_flat_router_rows_at_16_experts():
    h = hffn(num_experts=16)
    assert h.num_promoted == 16
    h.eval()
    x = torch.randn(2, 4, 32)
    with torch.no_grad():
        h(x)
    h_rows = h.last_router_rows_read
    flat = NatlifeSparseFFN(NatlifeSparseConfig(
        d_model=32, expert_hidden=48, shared_hidden=32, top_k=2, num_experts=16))
    flat.eval()
    with torch.no_grad():
        flat(x)
    flat_rows = flat.last_router_rows_read
    assert h_rows == 8 and flat_rows == 16
    assert h.active_router_parameter_count() < flat.active_router_parameter_count()
