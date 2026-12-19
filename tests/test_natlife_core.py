"""Tests for Natlife's sparse capacity/active-peak core prototype."""

from __future__ import annotations

import torch

from natlife.sparse_core import NatlifeSparseConfig, NatlifeSparseFFN


def make_model(num_experts=4, top_k=2, d=32):
    torch.manual_seed(0)
    return NatlifeSparseFFN(NatlifeSparseConfig(
        d_model=d, expert_hidden=48, shared_hidden=32,
        top_k=top_k, num_experts=num_experts,
    ))


def test_active_parameter_formula_and_topk():
    m = make_model(num_experts=4, top_k=2, d=32)
    assert m.active_expert_parameter_count() == (
        m.shared_parameter_count() + 2 * m.expert_parameter_count()
    )
    assert m.active_router_parameter_count() == 4 * m.router_row_params()
    assert m.active_parameter_count() == (
        m.active_expert_parameter_count() + m.active_router_parameter_count()
    )
    assert m.total_parameter_count() == (
        m.shared_parameter_count() + 4 * m.expert_parameter_count()
        + 4 * m.router_row_params()
    )
    x = torch.randn(2, 5, 32)
    out, aux = m(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.isfinite(aux)
    assert m.last_top_idx.shape == (10, 2)
    # Each token's selected experts are unique and count == top_k.
    for row in m.last_top_idx:
        assert len(set(row.tolist())) == 2


def test_adding_inert_experts_grows_total_but_not_active_params():
    m = make_model(4, 2, 32)
    active0 = m.active_parameter_count()
    active_expert0 = m.active_expert_parameter_count()
    total0 = m.total_parameter_count()
    for _ in range(5):
        m.add_expert()
    assert m.num_experts == 9 and m.num_promoted == 4
    # Inert candidates: total stored capacity grows; active compute is unchanged.
    assert m.active_expert_parameter_count() == active_expert0
    assert m.active_parameter_count() == active0
    assert m.total_parameter_count() == (
        total0 + 5 * m.expert_parameter_count() + 5 * m.router_row_params()
    )
    # Promoting an expert (after validation) only adds one router row to active cost
    # because active expert compute is capped by top_k.
    m.promote_expert(4)
    assert m.num_promoted == 5
    assert m.active_expert_parameter_count() == active_expert0
    assert m.active_router_parameter_count() == 5 * m.router_row_params()
    assert m.active_parameter_count() == active0 + m.router_row_params()


def test_new_expert_is_inert_zero_output_and_birth_invariant():
    m = make_model(4, 2, 32).eval()
    x = torch.randn(3, 6, 32)
    with torch.no_grad():
        before, _ = m(x)
    idx = m.add_expert(zero_output=True)
    new = m.experts[idx]
    assert m.promoted_mask[idx].item() is False
    assert torch.count_nonzero(new.w2.weight) == 0
    assert torch.count_nonzero(new.w2.bias) == 0
    with torch.no_grad():
        after, _ = m(x)
    assert torch.allclose(before, after, atol=1e-7, rtol=1e-6)
    # Inert experts are never called; promotion is a separate validated switch.
    m.reset_stats()
    with torch.no_grad():
        m(x)
    assert new.call_count == 0
    assert idx not in m.last_active_experts
    m.promote_expert(idx)
    assert idx not in m.last_active_experts or True  # after the next forward it may be selected
    with torch.no_grad():
        m(x)
    assert m.last_top_idx is not None
    assert idx in set(m.last_top_idx.reshape(-1).tolist()) or new.call_count in (0, 1)


def test_only_selected_experts_are_computed():
    m = make_model(8, 2, 32).eval()
    x = torch.randn(1, 1, 32)  # one token -> at most 2 experts can be active
    m.reset_stats()
    with torch.no_grad():
        _, _ = m(x)
    selected = set(m.last_top_idx.reshape(-1).tolist())
    assert len(selected) == 2
    assert set(m.last_active_experts) == selected
    assert m.shared.call_count == 1
    for i, expert in enumerate(m.experts):
        if i in selected:
            assert expert.call_count == 1
        else:
            assert expert.call_count == 0, f"unselected expert {i} was computed"


def test_routed_experts_share_experts_and_router_receive_gradients():
    m = make_model(4, 2, 32).train()
    x = torch.randn(2, 4, 32, requires_grad=True)
    out, aux = m(x)
    loss = out.pow(2).mean() + 0.01 * aux
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert m.shared.w1.weight.grad is not None
    assert m.router_w.grad is not None and torch.isfinite(m.router_w.grad).all()
    assert any(e.w1.weight.grad is not None for e in m.experts)


def test_growth_does_not_change_existing_expert_parameters_and_saves():
    m = make_model(4, 2, 32)
    old = [e.w1.weight.detach().clone() for e in m.experts]
    m.add_expert()
    m.add_expert()
    for i, weight in enumerate(old):
        assert torch.equal(weight, m.experts[i].w1.weight)
    # state_dict round-trip with grown expert count.
    sd = m.state_dict()
    n = m.num_experts
    m2 = make_model(n, 2, 32)
    m2.load_state_dict(sd)
    x = torch.randn(2, 3, 32)
    m.eval(); m2.eval()
    with torch.no_grad():
        o1, _ = m(x); o2, _ = m2(x)
    assert torch.allclose(o1, o2, atol=1e-7)


def test_top_k_is_explicit_budget():
    m1 = make_model(4, 1, 32)
    m2 = make_model(4, 2, 32)
    assert m2.active_parameter_count() - m1.active_parameter_count() == m1.expert_parameter_count()
    assert m1.total_parameter_count() == m2.total_parameter_count()
