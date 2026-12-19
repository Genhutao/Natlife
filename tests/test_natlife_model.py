"""N1 tests: Natlife sparse core + Adhara2 attention/RMSNorm wiring."""

from __future__ import annotations

import torch

from natlife.model import NatlifeConfig, NatlifeModel, load_bytebpe_tokenizer


def tiny_model():
    torch.manual_seed(0)
    cfg = NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
    )
    return NatlifeModel(cfg)


def test_forward_masked_loss_and_backward():
    m = tiny_model()
    ids = torch.randint(0, 512, (2, 8))
    labels = torch.full_like(ids, -100)
    labels[:, 4:] = ids[:, 4:]
    out = m(ids, labels=labels)
    assert out["logits"].shape == (2, 8, 512)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    assert m.tok_emb.weight.grad is not None and torch.isfinite(m.tok_emb.weight.grad).all()
    assert any(b.sparse.router_w.grad is not None for b in m.blocks)
    assert any(e.w1.weight.grad is not None for b in m.blocks for e in b.sparse.experts)


def test_growth_is_birth_inert_and_keeps_active_expert_compute():
    m = tiny_model().eval()
    ids = torch.randint(0, 512, (2, 8))
    with torch.no_grad():
        before = m(ids)["logits"]
    total0 = m.total_parameter_count()
    active0 = m.active_parameter_count("router")
    active_expert0 = m.active_expert_parameter_count()
    for _ in range(4):
        m.add_expert_all_layers()
    assert m.blocks[0].sparse.num_experts == 8
    assert m.blocks[0].sparse.num_promoted == 4
    with torch.no_grad():
        after = m(ids)["logits"]
    assert torch.allclose(before, after, atol=1e-6, rtol=1e-5)
    assert m.total_parameter_count() > total0
    assert m.active_expert_parameter_count() == active_expert0
    assert m.active_parameter_count("router") == active0
    # Habit fast-path active count is independent of total/promoted expert count.
    habit0 = m.active_parameter_count("habit")
    m.promote_expert_all_layers(4)
    assert m.active_parameter_count("habit") == habit0
    assert m.active_parameter_count("router") > active0


def test_promotion_and_rollback_restore_outputs():
    m = tiny_model().eval()
    ids = torch.randint(0, 512, (2, 8))
    with torch.no_grad():
        base = m(ids)["logits"]
    idx = m.add_expert_all_layers()
    with torch.no_grad():
        inert = m(ids)["logits"]
    assert torch.allclose(base, inert, atol=1e-6, rtol=1e-5)
    m.promote_expert_all_layers(idx)
    with torch.no_grad():
        promoted = m(ids)["logits"]
    assert not torch.allclose(base, promoted, atol=1e-6, rtol=1e-5)
    m.demote_expert_all_layers(idx)
    with torch.no_grad():
        rolled_back = m(ids)["logits"]
    assert torch.allclose(base, rolled_back, atol=1e-6, rtol=1e-5)


def test_habit_route_cache_hit_is_bounded_and_exact_for_single_token():
    m = tiny_model().eval()
    ids = torch.tensor([[7]])  # one token: cached top-k route equals per-token route
    with torch.no_grad():
        first = m(ids, route_cue="预算表核对")
    assert [r["source"] for r in first["route_info"]] == ["router", "router"]
    with torch.no_grad():
        second = m(ids, route_cue="预算表核对")
    assert [r["source"] for r in second["route_info"]] == ["habit_hint", "habit_hint"]
    assert all(r["router_rows_read"] == 2 for r in second["route_info"])
    assert torch.allclose(first["logits"], second["logits"], atol=1e-6, rtol=1e-5)
    stats = m.route_cache_stats()
    assert all(s["hits"] == 1 and s["misses"] == 1 and s["size"] == 1 for s in stats)
    # Growth invalidates habit routes.
    m.add_expert_all_layers()
    assert all(s["size"] == 0 for s in m.route_cache_stats())


def test_bytebpe_tokenizer_wiring():
    tok = load_bytebpe_tokenizer()
    text = "已核对到第 36 行，下一步从第 37 行继续核对。"
    ids = tok.encode_chat_turn("继续核对预算。", ai_text=text, add_bos=True, add_eos=True,
                               start_thinking=False)
    assert ids and max(ids) < tok.vocab_size
    cfg = NatlifeConfig(
        vocab_size=tok.vocab_size, d_model=32, n_heads=4, n_kv_heads=2, n_layers=1,
        max_seq_len=64, local_window_size=32, global_attn_every=1,
        top_k=1, initial_experts=2, expert_hidden=48, shared_hidden=32,
    )
    m = NatlifeModel(cfg).eval()
    with torch.no_grad():
        out = m(torch.tensor([ids[:32]]))
    assert out["logits"].shape[0] == 1 and out["logits"].shape[1] == min(32, len(ids))
    assert torch.isfinite(out["logits"]).all()
    decoded = tok.decode(ids)
    assert "第 36 行" in decoded and "第 37 行" in decoded
