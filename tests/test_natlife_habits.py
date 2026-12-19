"""Round 3 tests: habit library, fast/deliberate arbitration, rollback, runtime."""

from __future__ import annotations

import torch

from natlife.habits import (
    STATUS_ACTIVE, STATUS_CANDIDATE, STATUS_EXPIRED, STATUS_RETIRED, HabitArbiter,
    HabitLibrary,
)
from natlife.model import NatlifeConfig, NatlifeModel
from natlife.runtime import HabitRuntime


def make_lib(tmp_path=None):
    path = ":memory:" if tmp_path is None else tmp_path / "habits.db"
    return HabitLibrary(path)


def make_active(lib, cues=("预算表", "核对"), experts=(0, 1), **kwargs):
    for _ in range(2):
        out = lib.observe_trace(scope="personal", cues=cues, expert_ids=experts,
                                success=True, verified=True, path="核对预算表",
                                expected_outcome="继续核对下一行", **kwargs)
    return out["habit"]


def tiny_model():
    torch.manual_seed(0)
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    ))


def test_formation_requires_repeated_verified_success_and_persists(tmp_path):
    lib = make_lib(tmp_path)
    arb = HabitArbiter(lib)
    # Unverified success does not even create a habit.
    r = lib.observe_trace(scope="personal", cues=["预算表"], expert_ids=[0, 1],
                          success=True, verified=False)
    assert r["ignored"] is True and r["habit"] is None
    assert lib.list(scope="personal") == []
    assert arb.decide(["预算表"]).mode == "deliberate"
    # First verified success -> candidate only.
    r1 = lib.observe_trace(scope="personal", cues=["预算表", "核对"], expert_ids=[0, 1],
                           success=True, verified=True, path="核对预算表")
    assert r1["habit"]["status"] == STATUS_CANDIDATE
    assert arb.decide(["预算表", "核对"]).mode == "deliberate"
    # Second verified success -> active habit.
    r2 = lib.observe_trace(scope="personal", cues=["预算表", "核对"], expert_ids=[0, 1],
                           success=True, verified=True, path="核对预算表")
    h = r2["habit"]
    assert h["status"] == STATUS_ACTIVE and h["success_count"] == 2
    d = arb.decide(["预算表", "核对"])
    assert d.mode == "habit" and d.expert_ids == [0, 1] and d.steps_budget == 1
    assert d.habit["habit_id"] == h["habit_id"]
    lib.close()

    # Reopen from SQLite: habit survives, no in-memory state needed.
    lib2 = make_lib(tmp_path)
    try:
        d2 = HabitArbiter(lib2).decide(["核对", "预算表"])
        assert d2.mode == "habit" and d2.habit["habit_id"] == h["habit_id"]
        assert lib2.history(h["habit_id"])
        assert lib2.events(h["habit_id"])
    finally:
        lib2.close()


def test_arbitration_signals_and_external_gate():
    lib = make_lib()
    arb = HabitArbiter(lib)
    h = make_active(lib)
    hid = h["habit_id"]

    assert arb.decide(["预算表", "核对"]).mode == "habit"
    # Safety/permission is an external gate: even a matching habit is blocked.
    d = arb.decide(["预算表", "核对"], signals={"permission_ok": False})
    assert d.mode == "blocked" and d.reason == "external_gate"
    assert d.expert_ids == [] and d.steps_budget == 0

    checks = [
        ({"conflict": True}, "verify", "conflicting_evidence"),
        ({"hce": 0.9}, "verify", "high_hce_or_confusion"),
        ({"confusion": 0.9}, "verify", "high_hce_or_confusion"),
        ({"uncertainty": 0.9}, "deliberate", "high_uncertainty"),
        ({"novelty": 0.9}, "deliberate", "novel_context"),
        ({"context_shift": True}, "deliberate", "context_shift"),
        ({"outcome_anomaly": True}, "deliberate", "outcome_anomaly"),
        ({"p_override": 0.2}, "deliberate", "low_p_or_a"),
        ({"a_override": 0.1}, "deliberate", "low_p_or_a"),
    ]
    for signals, mode, reason in checks:
        d = arb.decide(["预算表", "核对"], signals=signals)
        assert (d.mode, d.reason) == (mode, reason), (signals, d)
        assert d.expert_ids == []
        assert d.steps_budget == arb.deliberate_steps
    # No matching habit -> deliberate.
    d = arb.decide(["完全无关的线索"])
    assert d.mode == "deliberate" and d.reason == "no_habit"

    # Two equally good habits with different paths -> clarify.
    make_active(lib, cues=["预算表", "核对"], experts=[2, 3], context_signature="other")
    d = arb.decide(["预算表", "核对"])
    assert d.mode == "clarify" and d.reason == "ambiguous_habit"
    assert d.habit is not None


def test_failure_retirement_rollback_expiry_reset_and_low_a():
    lib = make_lib()
    arb = HabitArbiter(lib)
    h = make_active(lib)
    hid = h["habit_id"]
    active_version = h["version"]
    assert h["status"] == STATUS_ACTIVE

    # One verified failure: active -> candidate, fast route stops.
    lib.observe_trace(scope="personal", cues=["预算表", "核对"], expert_ids=[0, 1],
                      success=False, verified=True)
    cur = lib.get(hid)
    assert cur.status == STATUS_CANDIDATE and cur.p_value < 0.7
    assert arb.decide(["预算表", "核对"]).mode == "deliberate"
    # Second failure: retired.
    lib.observe_trace(scope="personal", cues=["预算表", "核对"], expert_ids=[0, 1],
                      success=False, verified=True)
    cur = lib.get(hid)
    assert cur.status == STATUS_RETIRED
    assert arb.decide(["预算表", "核对"]).mode == "deliberate"
    # Rollback restores the active version's state/P; new version is audited.
    restored = lib.rollback(hid, active_version)
    assert restored is not None and restored.status == STATUS_ACTIVE
    assert restored.p_value == h["p_value"]
    assert restored.version > cur.version
    assert arb.decide(["预算表", "核对"]).mode == "habit"
    assert any(e["event_type"] == "rollback" for e in lib.events(hid))

    # Low A signal eventually forces deliberate even with good P.
    lib.record_outcome(hid, success=True, verified=True, a_value=0.0)
    lib.record_outcome(hid, success=True, verified=True, a_value=0.0)
    assert lib.get(hid).a_value < arb.min_a
    assert arb.decide(["预算表", "核对"]).mode == "deliberate"

    # Expiry: a habit past expires_at is not matched and can be expired in batch.
    lib2 = make_lib()
    arb2 = HabitArbiter(lib2)
    exp = make_active(lib2, cues=["续费"], experts=[0, 1],
                      expires_at="2026-12-19T10:00:00+00:00",
                      now="2026-12-19T09:00:00+00:00")
    assert arb2.decide(["续费"], now="2026-12-19T09:30:00+00:00").mode == "habit"
    assert arb2.decide(["续费"], now="2026-12-19T10:30:00+00:00").mode == "deliberate"
    assert lib2.expire_due(now="2026-12-19T10:30:00+00:00") == [exp["habit_id"]]
    assert lib2.get(exp["habit_id"]).status == STATUS_EXPIRED

    # User reset retires active/candidate habits in scope.
    reset = lib.reset_scope("personal")
    assert hid in reset
    assert lib.get(hid).status == STATUS_RETIRED


def test_runtime_habit_route_hint_feedback_and_blocked():
    lib = make_lib()
    h = make_active(lib, cues=["预算表", "核对"], experts=[0, 1])
    model = tiny_model().eval()
    runtime = HabitRuntime(lib, HabitArbiter(lib), model)
    ids = torch.randint(0, 512, (1, 8))

    # Habit path forces the habit's expert subset into the model.
    decision, out = runtime.act(ids, ["预算表", "核对"])
    assert decision.mode == "habit"
    assert out is not None
    assert [r["source"] for r in out["route_info"]] == ["habit_hint", "habit_hint"]
    assert all(set(r["active_experts"]) == {0, 1} for r in out["route_info"])
    # Verified success updates the habit's P/A and counts.
    before = lib.get(h["habit_id"])
    updated = runtime.finish(decision, success=True, verified=True, a_value=0.9)
    assert updated is not None and updated.success_count == before.success_count + 1
    assert updated.a_value > before.a_value

    # Conflict signal -> verify; no forced habit route, and outcome does not update habit.
    p_before = lib.get(h["habit_id"]).p_value
    d2, out2 = runtime.act(ids, ["预算表", "核对"], signals={"conflict": True})
    assert d2.mode == "verify"
    assert out2 is not None
    assert all(r["source"] != "habit_hint" for r in out2["route_info"])
    assert runtime.finish(d2, success=True, verified=True) is None
    assert lib.get(h["habit_id"]).p_value == p_before

    # Blocked by external gate: runtime must not execute the model.
    d3, out3 = runtime.act(ids, ["预算表", "核对"], signals={"permission_ok": False})
    assert d3.mode == "blocked" and out3 is None
    assert runtime.finish(d3, success=True, verified=True) is None

    # A verified failure through the habit path drops P and stops fast routing.
    d4, out4 = runtime.act(ids, ["预算表", "核对"])
    assert d4.mode == "habit" and out4 is not None
    runtime.finish(d4, success=False, verified=True)
    assert lib.get(h["habit_id"]).status != STATUS_ACTIVE
    assert runtime.begin(["预算表", "核对"]).mode == "deliberate"
