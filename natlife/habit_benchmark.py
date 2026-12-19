"""Round-3 probe: habit formation, arbitration, runtime route hint, failure/rollback."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .habits import HabitArbiter, HabitLibrary
from .model import NatlifeConfig, NatlifeModel
from .runtime import HabitRuntime

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "habit_probe.json")
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    lib = HabitLibrary(":memory:")
    arb = HabitArbiter(lib)
    model = NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    )).eval()
    runtime = HabitRuntime(lib, arb, model)
    cues = ["预算表", "核对"]
    ids = torch.randint(0, 512, (1, 8))

    unverified = lib.observe_trace(scope="personal", cues=cues, expert_ids=[0, 1],
                                   success=True, verified=False)
    one = lib.observe_trace(scope="personal", cues=cues, expert_ids=[0, 1],
                            success=True, verified=True, path="核对预算表")
    two = lib.observe_trace(scope="personal", cues=cues, expert_ids=[0, 1],
                            success=True, verified=True, path="核对预算表")
    h = two["habit"]
    d_habit, out_habit = runtime.act(ids, cues)
    p_before = lib.get(h["habit_id"]).p_value
    after_success = runtime.finish(d_habit, success=True, verified=True, a_value=0.8)
    d_conflict, out_conflict = runtime.act(ids, cues, signals={"conflict": True})
    d_blocked, out_blocked = runtime.act(ids, cues, signals={"permission_ok": False})
    d_fail, out_fail = runtime.act(ids, cues)
    runtime.finish(d_fail, success=False, verified=True)
    after_fail = lib.get(h["habit_id"])
    rollback = lib.rollback(h["habit_id"], h["version"])
    d_after_rollback, _ = runtime.act(ids, cues)
    # Expiry scenario on a separate library.
    lib2 = HabitLibrary(":memory:")
    arb2 = HabitArbiter(lib2)
    for _ in range(2):
        lib2.observe_trace(scope="personal", cues=["续费"], expert_ids=[0, 1], success=True,
                           verified=True, expires_at="2026-12-19T10:00:00+00:00",
                           now="2026-12-19T09:00:00+00:00")
    before_expiry = arb2.decide(["续费"], now="2026-12-19T09:30:00+00:00").mode
    after_expiry = arb2.decide(["续费"], now="2026-12-19T10:30:00+00:00").mode
    expired_ids = lib2.expire_due(now="2026-12-19T10:30:00+00:00")

    result = {
        "probe": "Natlife Round 3 habit/arbitration/runtime closed-loop (tiny model)",
        "formation": {
            "unverified_ignored": bool(unverified["ignored"]),
            "after_one_success": one["habit"]["status"] if one["habit"] else None,
            "after_two_successes": h["status"],
            "cues": h["cues"], "expert_ids": h["expert_ids"], "version": h["version"],
        },
        "habit_decision": {"mode": d_habit.mode, "reason": d_habit.reason,
                           "expert_ids": d_habit.expert_ids, "steps_budget": d_habit.steps_budget,
                           "model_sources": [r["source"] for r in out_habit["route_info"]],
                           "model_active_experts": [r["active_experts"] for r in out_habit["route_info"]]},
        "feedback": {"p_before": p_before, "p_after_success": after_success.p_value,
                     "status_after_one_failure": after_fail.status,
                     "p_after_one_failure": after_fail.p_value},
        "arbitration": {
            "conflict_mode": d_conflict.mode, "conflict_reason": d_conflict.reason,
            "conflict_model_sources": [r["source"] for r in out_conflict["route_info"]],
            "blocked_mode": d_blocked.mode, "blocked_model_executed": out_blocked is not None,
        },
        "rollback": {"restored_status": rollback.status if rollback else None,
                     "restored_p": rollback.p_value if rollback else None,
                     "decision_after_rollback": d_after_rollback.mode},
        "expiry": {"before": before_expiry, "after": after_expiry, "expired_ids": expired_ids},
        "notes": ["tiny untrained model; arbitration/runtime mechanics only, no capability claim",
                  "habit fast path uses route_hint; conflict/blocked do not force habit route",
                  "external permission gate blocks before model execution"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
