"""Round 4 tests: offline consolidation / growth loop (A5)."""

from __future__ import annotations

import json

import torch

from fusion.patch_memory import PatchMemory, PatchStore
from natlife.consolidation import OfflineConsolidator
from natlife.habits import STATUS_ACTIVE, HabitLibrary
from natlife.model import NatlifeConfig, NatlifeModel


def tiny_model():
    torch.manual_seed(0)
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    ))


def adapter_probes(seqs, state_vec):
    return [{"input_ids": torch.tensor([s]), "labels": torch.tensor([s]),
             "state_vec": state_vec} for s in seqs]


def test_memory_and_habit_consolidation_and_audit(tmp_path):
    mem = PatchMemory(PatchStore(":memory:"))
    for gist, detail in [("周一核对预算表到第 36 行", "回执 rc_1"),
                         ("周二核对预算表到第 37 行", "回执 rc_2")]:
        mem.remember_episode(scope="personal", gist=gist, cues=["预算表"], theme="预算表",
                             details=[{"content": detail}], source_refs=["budget_table"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="128,460 元",
                  source_refs=["budget_table"], cues=["预算表", "金额"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="131,200 元",
                  source_refs=["budget_table/v3"], cues=["预算表", "金额"])
    lib = HabitLibrary(":memory:")
    audit_path = tmp_path / "audit.jsonl"
    con = OfflineConsolidator(patch_memory=mem, habit_library=lib, audit_path=audit_path)

    m = con.consolidate_memory(summary="预算表已核对到第 37 行")
    assert len(m["concepts"]) == 1 and m["concepts"][0]["created"] is True
    assert len(m["conflicts"]) == 1 and m["rehearsal_items"] >= 1
    assert m["weights_changed"] is False

    traces = [
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": True},
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": True},
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": False},
        {"cues": ["续费"], "expert_ids": [0, 1], "success": True, "verified": True,
         "expires_at": "2026-12-19T10:00:00+00:00"},
        {"cues": ["续费"], "expert_ids": [0, 1], "success": True, "verified": True,
         "expires_at": "2026-12-19T10:00:00+00:00"},
    ]
    h = con.consolidate_habits(traces, now="2026-12-19T09:00:00+00:00")
    assert h["traces"] >= 2 and h["active_habits"] == 2
    active_cues = {tuple(x.cues) for x in lib.list(scope="personal", status=STATUS_ACTIVE)}
    assert active_cues == {("预算表", "核对"), ("续费",)}
    # Expire the habit that is due later; consolidation audits expiry.
    h2 = con.consolidate_habits([], now="2026-12-19T11:00:00+00:00")
    assert h2["expired"]
    remaining = lib.list(scope="personal", status=STATUS_ACTIVE)
    assert [x.cues for x in remaining] == [["预算表", "核对"]]

    d = con.delete_source("budget_table/v3")
    assert d["deleted_patch_ids"]
    assert con.patch_memory.reconstruct("预算表", scope="personal", include_details=True)["conflicts"] == []
    # Audit trail is written and readable.
    events = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    types = [e["event"] for e in events]
    assert {"memory_consolidated", "habits_consolidated", "source_deleted"}.issubset(types)


def test_adapter_update_accepts_heldout_improvement_and_freezes_base(tmp_path):
    model = tiny_model()
    sv = torch.randn(1, 24)
    train = adapter_probes([
        [7, 8, 9, 10, 11, 12, 13, 14], [7, 8, 9, 10, 11, 12, 13, 15],
        [7, 8, 9, 10, 11, 12, 13, 16], [7, 8, 9, 10, 11, 12, 13, 17],
        [20, 21, 22, 23, 24, 25, 26, 27], [20, 21, 22, 23, 24, 25, 26, 28],
        [20, 21, 22, 23, 24, 25, 26, 29], [20, 21, 22, 23, 24, 25, 26, 30],
    ], sv)
    val = adapter_probes([[7, 8, 9, 10, 11, 12, 13, 18],
                          [20, 21, 22, 23, 24, 25, 26, 31]], sv)  # held-out last tokens
    before_base = {n: p.detach().clone() for n, p in model.named_parameters()
                   if not n.startswith("state_adapter.")}
    con = OfflineConsolidator(model=model, audit_path=tmp_path / "audit.jsonl")
    r = con.validate_and_update_adapter(train, val, steps=30, lr=0.05,
                                        min_delta=1e-3, max_regression=1e-3)
    assert r["accepted"] is True and r["version"] == 1
    assert r["delta"] < -1e-3 and r["base_unchanged"] is True and r["adapter_changed"] is True
    for n, p in model.named_parameters():
        if not n.startswith("state_adapter."):
            assert torch.equal(p, before_base[n]), f"base parameter changed: {n}"
    assert any(e["event"] == "adapter_update" and e["accepted"] for e in con.audit.read())


def test_adapter_update_rejects_and_rolls_back_when_validation_fails(tmp_path):
    model = tiny_model()
    sv = torch.randn(1, 24)
    train = adapter_probes([[1, 2, 3, 4, 5, 6, 7, 8]], sv)
    val = adapter_probes([[30, 31, 32, 33, 34, 35, 36, 37],
                          [40, 41, 42, 43, 44, 45, 46, 47]], sv)
    before_adapter = {k: v.detach().clone() for k, v in model.state_adapter.state_dict().items()}
    before_base = {n: p.detach().clone() for n, p in model.named_parameters()
                   if not n.startswith("state_adapter.")}
    con = OfflineConsolidator(model=model)
    # Use an unreachable improvement threshold so the gate rejects after training
    # and must roll the adapter back to its exact pre-update state.
    r = con.validate_and_update_adapter(train, val, steps=30, lr=0.05,
                                        min_delta=100.0, max_regression=1e-3)
    assert r["accepted"] is False and r["version"] == 0
    assert r["adapter_changed"] is False and r["base_unchanged"] is True
    for k, v in model.state_adapter.state_dict().items():
        assert torch.equal(v, before_adapter[k]), f"adapter not rolled back: {k}"
    for n, p in model.named_parameters():
        if not n.startswith("state_adapter."):
            assert torch.equal(p, before_base[n])
    assert any(e["event"] == "adapter_update" and not e["accepted"] for e in con.audit.read())


def test_expert_promotion_gate_accept_reject_and_rollback(tmp_path):
    model = tiny_model()
    con = OfflineConsolidator(model=model, audit_path=tmp_path / "audit.jsonl")
    ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[1, 2, 3, 4]])
    probes = [{"input_ids": ids, "labels": labels}]
    good = model.add_expert_all_layers(zero_output=True)
    bad = model.add_expert_all_layers(zero_output=True)
    params_before = {n: p.detach().clone() for n, p in model.named_parameters()}

    # Controlled validation: promoting candidate 4 improves the metric.
    def good_eval(m, _probes):
        return 0.5 if bool(m.blocks[0].sparse.promoted_mask[good].item()) else 1.0
    r = con.validate_expert_candidate(good, probes, min_delta=1e-3,
                                      max_regression=1e-3, eval_fn=good_eval)
    assert r["accepted"] is True and r["version"] == 1
    assert r["promoted_after"] is True and r["base_unchanged"] is True
    assert all(bool(b.sparse.promoted_mask[good].item()) for b in model.blocks)

    # Controlled validation: promoting candidate 5 worsens the metric -> rollback.
    def bad_eval(m, _probes):
        return 1.2 if bool(m.blocks[0].sparse.promoted_mask[bad].item()) else 1.0
    r2 = con.validate_expert_candidate(bad, probes, min_delta=1e-3,
                                       max_regression=1e-3, eval_fn=bad_eval)
    assert r2["accepted"] is False and r2["promoted_after"] is False
    assert all(not bool(b.sparse.promoted_mask[bad].item()) for b in model.blocks)
    assert r2["base_unchanged"] is True
    # Candidate weights are unchanged and all base/existing parameters are unchanged.
    for n, p in model.named_parameters():
        assert torch.equal(p, params_before[n]), f"unexpected weight change: {n}"
    events = [e["event"] for e in con.audit.read()]
    assert events.count("expert_promotion") == 2
