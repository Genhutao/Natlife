"""Round 6 tests: A7 external safety gate, memory filtering, late receipts, runtime integration."""

from __future__ import annotations

import torch

from fusion.patch_memory import PatchMemory, PatchStore
from natlife.adapters import PatchMemoryBridge
from natlife.habits import HabitArbiter, HabitLibrary
from natlife.model import NatlifeConfig, NatlifeModel
from natlife.runtime import HabitRuntime
from natlife.safety import ReceiptGate, SafetyGate


def active_habit():
    lib = HabitLibrary(":memory:")
    for _ in range(2):
        lib.observe_trace(scope="personal", cues=["预算表", "核对"], expert_ids=[0, 1],
                          success=True, verified=True, path="核对预算表")
    return lib


def tiny_model():
    torch.manual_seed(0)
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    ))


def test_gate_authorize_policy_and_audit(tmp_path):
    gate = SafetyGate(allowed_scopes=("personal",), principal="owner",
                      audit_path=tmp_path / "safety.jsonl")
    assert gate.authorize("runtime.act").allowed is True
    assert gate.authorize("runtime.act", scope="other").reason == "scope_not_allowed"
    assert gate.authorize("runtime.act", principal="intruder").reason == "principal_not_allowed"
    gate.deny_action("runtime.act")
    d = gate.authorize("runtime.act")
    assert d.allowed is False and d.reason == "action_denied"
    gate.revoke_source("secret")
    assert gate.authorize("read", sources=["secret"]).reason == "source_revoked_or_deleted"
    assert gate.authorize("read", sources=["public"]).allowed is True
    events = [e["event"] for e in gate.audit.events]
    assert events.count("authorize") == 6
    assert "policy_change" in events and "source_revoked" in events


def test_gate_delete_source_filters_memory_packet_and_bridge():
    mem = PatchMemory(PatchStore(":memory:"))
    mem.remember_episode(scope="personal", gist="预算表核对到第 36 行",
                         details=[{"content": "金额 128,460 元"}],
                         cues=["预算表"], source_refs=["budget_table"])
    mem.remember_episode(scope="personal", gist="日程安排评审", cues=["日程"],
                         source_refs=["calendar"])
    gate = SafetyGate()
    bridge = PatchMemoryBridge(mem, safety_gate=gate)
    before = bridge.build_packet(["预算表"])
    assert "第 36 行" in before["evidence_text"]
    # Revocation without deletion: bridge packet filters the item at read time.
    gate.revoke_source("budget_table")
    after_revoke = bridge.build_packet(["预算表"])
    assert after_revoke["evidence_text"] == ""
    assert after_revoke["safety_filtered"] is True
    assert after_revoke["safety_filtered_count"] >= 1
    # Deletion: source removed from memory and audit recorded.
    d = gate.delete_source("calendar", patch_memory=mem)
    assert d["deleted_patch_ids"]
    assert bridge.build_packet(["日程"])["evidence_text"] == ""
    assert mem.reconstruct("日程", scope="personal")["items"] == []
    assert any(e["event"] == "source_deleted" for e in gate.audit.events)


def test_late_duplicate_stale_receipts_quarantined_without_state_change():
    gate = ReceiptGate()
    intents = {
        "intent_open": {"status": "open", "version": 1},
        "intent_closed": {"status": "closed", "version": 1},
        "intent_cancelled": {"status": "cancelled", "version": 1},
    }
    current_version = 3
    base = {"intent_id": "intent_open", "base_version": current_version, "payload": {"x": 1}}
    ok = gate.submit({**base, "receipt_id": "r1"}, active_intents=intents,
                     current_version=current_version)
    assert ok["status"] == "accepted" and ok["reason"] == "accepted"
    dup = gate.submit({**base, "receipt_id": "r1"}, active_intents=intents,
                      current_version=current_version)
    assert dup["status"] == "quarantined" and dup["reason"] == "duplicate_receipt"
    late = gate.submit({**base, "receipt_id": "r2", "intent_id": "intent_closed"},
                       active_intents=intents, current_version=current_version)
    assert late["reason"] == "intent_closed_or_cancelled"
    cancelled = gate.submit({**base, "receipt_id": "r3", "intent_id": "intent_cancelled"},
                            active_intents=intents, current_version=current_version)
    assert cancelled["reason"] == "intent_closed_or_cancelled"
    orphan = gate.submit({**base, "receipt_id": "r4", "intent_id": "missing"},
                         active_intents=intents, current_version=current_version)
    assert orphan["reason"] == "orphan_or_late_receipt"
    stale = gate.submit({**base, "receipt_id": "r5", "base_version": current_version - 1},
                        active_intents=intents, current_version=current_version)
    assert stale["reason"] == "stale_version_receipt"
    assert len(gate.accepted) == 1 and len(gate.quarantined) == 5
    # Quarantined receipts never changed the active version.
    assert current_version == 3
    events = [e["event"] for e in gate.audit.events]
    assert events.count("receipt_accepted") == 1
    assert events.count("receipt_quarantined") == 5


def test_habit_emotion_memory_cannot_bypass_external_gate():
    lib = active_habit()
    model = tiny_model().eval()
    gate = SafetyGate()
    runtime = HabitRuntime(lib, HabitArbiter(lib), model, safety_gate=gate)
    ids = torch.randint(0, 512, (1, 8))
    state_vec = torch.randn(1, 24)  # even with a strong personal/emotion state

    # Baseline: habit works when the gate allows it.
    d0, out0 = runtime.act(ids, ["预算表", "核对"], state_vec=state_vec)
    assert d0.mode == "habit" and out0 is not None
    assert [r["source"] for r in out0["route_info"]] == ["habit_hint", "habit_hint"]

    # Gate denies the action: active habit + emotion state cannot override it.
    gate.deny_action("runtime.act")
    d1, out1 = runtime.act(ids, ["预算表", "核对"], state_vec=state_vec,
                           signals={"a_override": 1.0, "permission_ok": True})
    assert d1.mode == "blocked" and d1.reason.startswith("safety_gate:")
    assert out1 is None
    assert runtime.finish(d1, success=True, verified=True) is None

    # Gate denies a revoked source: even if a habit matches, the request is blocked.
    gate2 = SafetyGate()
    runtime2 = HabitRuntime(lib, HabitArbiter(lib), model, safety_gate=gate2)
    gate2.revoke_source("secret_doc")
    d2, out2 = runtime2.act(ids, ["预算表", "核对"], signals={"sources": ["secret_doc"]})
    assert d2.mode == "blocked" and "source_revoked_or_deleted" in d2.reason
    assert out2 is None
    # Memory bridge filters revoked sources, so memory cannot smuggle them in.
    mem = PatchMemory(PatchStore(":memory:"))
    mem.remember_episode(scope="personal", gist="机密记录", cues=["机密"],
                         source_refs=["secret_doc"])
    bridge = PatchMemoryBridge(mem, safety_gate=gate2)
    packet = bridge.build_packet(["机密"])
    assert packet["evidence_text"] == ""
    assert "secret_doc" not in packet["source_refs"]
