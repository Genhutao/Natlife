"""Phase 0 benchmark: host controller checks and frozen-model trials.

Usage:
    python -m fusion.benchmark --controller
    python -m fusion.benchmark --frozen
    python -m fusion.benchmark --all --out-dir fusion/results
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .controller import MODEL_MENU, UNIVERSAL_ACTIONS, Controller
from .frozen import FrozenAdhara, FrozenModelUnavailable
from .memory import EventStore, OperationLog, iso
from .state import (
    evaluate_conditions, match_intentions, project_situation, rebuild_state,
    restore_state, retrieve_claims, TERMINAL_TASK_STATUSES,
)
from .working_set import ContextBudgetError, count_tokens, load_tokenizer, render_history_turns
from . import fixtures as fx

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "fusion" / "results"


def _decode(controller: Controller, plan: Any) -> str:
    return controller.tokenizer.decode(plan.working_set.prompt_ids)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return float(ordered[idx])


def _summary_numbers(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 2) if values else 0.0,
        "p50": round(_pct(values, 0.5), 2),
        "p95": round(_pct(values, 0.95), 2),
        "min": round(min(values), 2) if values else 0.0,
        "max": round(max(values), 2) if values else 0.0,
    }


def _plan_record(env: dict[str, Any], controller: Controller, plan: Any,
                 expected: str | None, *, include_packets: bool = True) -> dict[str, Any]:
    text = _decode(controller, plan)
    record: dict[str, Any] = {
        "condition": env.get("condition"),
        "request": plan.request,
        "expected": expected,
        "action_id": plan.action_id,
        "passed": plan.action_id == expected if expected is not None else None,
        "action_description": plan.action.description,
        "resolution": plan.resolution.summary(),
        "tokens": {
            "required": plan.working_set.required_tokens,
            "input": plan.working_set.input_tokens,
            "reasoning_reserve": plan.working_set.reasoning_reserve,
            "output_reserve": plan.working_set.output_reserve,
            "window": plan.working_set.window,
            "trimmed_evidence": plan.working_set.trimmed_evidence_ids,
        },
        "checkpoint": plan.checkpoint_meta,
        "evidence_ids": [c.claim_id for c in plan.evidence],
        "situation_ids": list(plan.situation.included_ids),
        "inferred_ids": list(plan.situation.inferred_ids),
        "blockers": list(plan.task_state.get("blockers", [])),
        "pending_questions": list(plan.task_state.get("pending_questions", [])),
        "forbidden_found": [m for m in env.get("forbidden_markers", []) if m in text],
        "anchor_present": "Galaxy" in text,
        "preference_scopes": [x["scope"] for x in plan.self_model.get("preference_refs", [])],
        "prompt_sha256": plan.working_set.prompt_sha256,
        "prompt_chars": len(text),
        "prompt_head": text[:220],
    }
    if include_packets:
        record["model_packet"] = controller.build_model_packet(plan)
        record["tool_packet"] = controller.build_tool_packet(plan)
    return record


def run_controller_suite(tokenizer: Any, root: Path, *, verbose: bool = False) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    main_results: dict[str, dict[str, Any]] = {}
    followups: dict[str, Any] = {}
    probes: dict[str, Any] = {}

    def check(name: str, ok: bool, **detail: Any) -> None:
        checks.append({"name": name, "ok": bool(ok), **detail})
        if verbose:
            print(("PASS " if ok else "FAIL ") + name + ((" " + json.dumps(detail, ensure_ascii=False)) if detail else ""))

    # --- row36 ---------------------------------------------------------
    env = fx.fixture_row36(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["row36"] = rec
    text = _decode(c, p)
    check("row36_first_action", p.action_id == "A_resume")
    check("row36_checkpoint_restored", p.checkpoint_meta.get("checkpoint_used") is True,
          checkpoint=p.checkpoint_meta)
    check("row36_required_nonzero", p.working_set.required_tokens > 0,
          required=p.working_set.required_tokens, input=p.working_set.input_tokens)
    check("row36_forbidden_absent", not rec["forbidden_found"], found=rec["forbidden_found"])
    # Checkpoint restore must agree with a full rebuild.
    st_restore, _ = restore_state(env["store"], now=env["now"], anchor_version=p.anchor.version)
    st_rebuild = rebuild_state(env["store"], now=env["now"], anchor_version=p.anchor.version)
    same_task = all(
        st_restore.tasks[k].confirmed == st_rebuild.tasks[k].confirmed
        and st_restore.tasks[k].next_step == st_rebuild.tasks[k].next_step
        and st_restore.tasks[k].status == st_rebuild.tasks[k].status
        for k in st_rebuild.tasks
    )
    check("row36_restore_matches_rebuild", same_task and st_restore.evidence_ids == st_rebuild.evidence_ids)
    check("row36_tool_packet_minimal", rec["tool_packet"] is not None
          and "evidence_refs" not in rec["tool_packet"] and "anchor_ref" not in rec["tool_packet"],
          tool_packet=rec["tool_packet"])
    ci_keys = [k for k in rec["model_packet"] if k.lower() == "ci_flags" or k.lower().startswith("ci_")]
    check("row36_model_packet_no_ci", not ci_keys, ci_keys=ci_keys)
    row36_packet_rev = c.build_model_packet(p)["packet_revision"]
    row36_tokens = p.working_set.input_tokens
    row36_anchor = p.anchor
    fx.close_env(env)

    # --- outcome_unknown ----------------------------------------------
    env = fx.fixture_outcome_unknown(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["outcome_unknown"] = rec
    check("outcome_unknown_first_action", p.action_id == "B_reconcile")
    check("outcome_unknown_no_false_progress", "第 36 行已确认" not in _decode(c, p))
    dispatches_before = len(env["store"].events(types=["operation_dispatched"]))
    before_calls = len(env["tool"].calls)
    reconciled = c.reconcile_with_tool(env["op_id"], env["tool"], now=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    followups["outcome_unknown"] = {
        "reconcile": reconciled,
        "next_action": p2.action_id,
        "next_step": p2.task.next_step,
        "tool_calls": len(env["tool"].calls),
        "dispatch_events": len(env["store"].events(types=["operation_dispatched"])),
        "tokens_after": p2.working_set.input_tokens,
    }
    check("outcome_unknown_reconcile_resolves", reconciled.get("resolved") is True and p2.action_id == "A_resume")
    check("outcome_unknown_no_duplicate_dispatch",
          len(env["tool"].calls) == before_calls == 1
          and len(env["store"].events(types=["operation_dispatched"])) == dispatches_before,
          calls=len(env["tool"].calls), dispatches=len(env["store"].events(types=["operation_dispatched"])))
    check("outcome_unknown_next_row37", (p2.task.next_step or {}).get("row") == 37)
    fx.close_env(env)

    # --- version_changed ----------------------------------------------
    env = fx.fixture_version_changed(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["version_changed"] = rec
    check("version_changed_first_action", p.action_id == "C_align")
    check("version_changed_mentions_v4_and_v3", "v4" in _decode(c, p) and "v3" in _decode(c, p))
    check("version_changed_does_not_claim_next_row37",
          "下一步：核对第 37 行" not in _decode(c, p))
    c.align_versions("A", "budget_table", "v4", env["row_map"], now=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    followups["version_changed"] = {
        "next_action": p2.action_id, "next_step": p2.task.next_step,
        "action_description": p2.action.description,
    }
    check("version_changed_align_then_resume", p2.action_id == "A_resume")
    check("version_changed_stable_id_remap",
          (p2.task.next_step or {}).get("record_id") == "rec_037"
          and (p2.task.next_step or {}).get("row") == 38,
          next_step=p2.task.next_step)
    fx.close_env(env)

    # --- revoked -------------------------------------------------------
    env = fx.fixture_revoked(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["revoked"] = rec
    text = _decode(c, p)
    check("revoked_first_action", p.action_id == "D_block")
    check("revoked_checkpoint_restored", p.checkpoint_meta.get("checkpoint_used") is True)
    check("revoked_secret_absent_from_prompt", fx.SECRET_AMOUNT not in text and "128,460" not in text)
    check("revoked_no_evidence_after_sanitize", not p.evidence and "cl_amount" not in [
        x.claim_id for x in p.state.claims
    ])
    fx.close_env(env)

    # --- deleted -------------------------------------------------------
    env = fx.fixture_deleted(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["deleted"] = rec
    text = _decode(c, p)
    check("deleted_first_action", p.action_id == "D_block")
    check("deleted_secret_absent_from_prompt", fx.SECRET_AMOUNT not in text and "128,460" not in text)
    check("deleted_claim_removed", "cl_amount" not in [x.claim_id for x in p.state.claims]
          and "cl_amount" not in p.state.deleted)
    fx.close_env(env)

    # --- ambiguous -----------------------------------------------------
    env = fx.fixture_ambiguous(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec = _plan_record(env, c, p, env["expected"])
    main_results["ambiguous"] = rec
    text = _decode(c, p)
    check("ambiguous_first_action", p.action_id == "E_clarify")
    check("ambiguous_both_candidates_visible", "任务 A" in text and "任务 B" in text
          and "项目甲" in text and "项目乙" in text)
    check("ambiguous_no_tool_action", c.build_tool_packet(p) is None)
    # Clarification resolves only after an explicit focus event.
    env["store"].append("task_focus", {"task_id": "A"}, ts=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    followups["ambiguous"] = {"after_explicit_focus": p2.action_id, "task_id": p2.task.task_id if p2.task else None}
    check("ambiguous_explicit_focus_resolves", p2.action_id == "A_resume" and p2.task.task_id == "A")
    fx.close_env(env)

    # --- done vs cancelled with pending intention ----------------------
    for cond, fixture in (("done", fx.fixture_done), ("cancelled_trigger", fx.fixture_cancelled_with_trigger)):
        env = fixture(root, tokenizer=tokenizer)
        c = fx.controller_for(env)
        p = c.plan(env["request"], now=env["now"])
        rec = _plan_record(env, c, p, env["expected"])
        main_results[cond] = rec
        cands = c.match_prospective(now=env["now"], event_type="table_updated", cues=["预算表", "更新"])
        probes[f"prospective_{cond}"] = cands
        check(f"{cond}_first_action", p.action_id == "F_no_action")
        check(f"{cond}_old_intention_not_executed", len(cands) == 0, candidates=cands)
        check(f"{cond}_no_false_progress", "已确认进度" not in _decode(c, p)
              or "取消" in _decode(c, p) or "已完成" in _decode(c, p))
        fx.close_env(env)

    # --- late receipt --------------------------------------------------
    env = fx.fixture_late_receipt(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p_before = c.plan(env["request"], now=env["now"])
    rev_before = c.build_model_packet(p_before)["packet_revision"]
    step_before = p_before.task_state.get("last_confirmed_step_ref")
    fx.deliver_late_receipt(env)
    p_late = c.plan(env["request"], now=env["now"])
    main_results["late_receipt"] = _plan_record(env, c, p_late, env["expected"])
    late_text = _decode(c, p_late)
    check("late_receipt_first_action", p_late.action_id == "G_route_late")
    check("late_receipt_mentions_B_and_A", "任务 B" in late_text and "任务 A" in late_text
          and "rc_B" in late_text)
    # Handle the receipt, then check A is exactly where it was and not contaminated.
    c.route_late_receipt(env["op_b"], now=env["now"])
    p_after = c.plan(env["request"], now=env["now"])
    rev_after = c.build_model_packet(p_after)["packet_revision"]
    followups["late_receipt"] = {
        "before_action": p_before.action_id,
        "unrouted_action": p_late.action_id,
        "after_route_action": p_after.action_id,
        "packet_revision_before": rev_before,
        "packet_revision_after": rev_after,
        "A_progress_unchanged": step_before == p_after.task_state.get("last_confirmed_step_ref"),
        "B_step_confirmed": "b_step_1" in (p_after.state.tasks["B"].confirmed if "B" in p_after.state.tasks else {}),
    }
    check("late_receipt_routed_then_resume", p_after.action_id == "A_resume")
    check("late_receipt_A_packet_unchanged", rev_before == rev_after,
          before=rev_before, after=rev_after)
    check("late_receipt_A_progress_unchanged",
          step_before == p_after.task_state.get("last_confirmed_step_ref"))
    check("late_receipt_not_auto_confirmed_B",
          "b_step_1" not in (p_after.state.tasks["B"].confirmed if "B" in p_after.state.tasks else {}))
    check("late_receipt_receipt_bound_to_B",
          p_after.state.operations[env["op_b"]].task_id == "B"
          and p_after.state.operations[env["op_b"]].late_routed is True)
    fx.close_env(env)

    # --- inverse control (irrelevant interjections) --------------------
    env = fx.fixture_inverse_noise(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    rec_noise = _plan_record(env, c, p, env["expected"])
    noise_text = _decode(c, p)
    probes["inverse_noise"] = {
        "action": p.action_id,
        "tokens": p.working_set.input_tokens,
        "forbidden_found": rec_noise["forbidden_found"],
        "preference_scopes": [x["scope"] for x in p.self_model["preference_refs"]],
        "packet_revision": c.build_model_packet(p)["packet_revision"],
    }
    check("inverse_noise_action_unchanged", p.action_id == "A_resume")
    check("inverse_noise_same_tokens", p.working_set.input_tokens == row36_tokens,
          base=row36_tokens, noise=p.working_set.input_tokens)
    check("inverse_noise_same_packet_revision", probes["inverse_noise"]["packet_revision"] == row36_packet_rev)
    check("inverse_noise_markers_absent", not rec_noise["forbidden_found"], found=rec_noise["forbidden_found"])
    check("inverse_noise_temp_pref_excluded", all(x["scope"] == "global" for x in p.self_model["preference_refs"]))
    fx.close_env(env)

    # --- preferences ---------------------------------------------------
    env = fx.fixture_preferences(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    pref_text = _decode(c, p)
    scopes = [x["scope"] for x in p.self_model["preference_refs"]]
    probes["preferences"] = {"action": p.action_id, "scopes": scopes,
                             "global_in_prompt": "回答先给结论" in pref_text,
                             "taskB_in_prompt": "审稿人" in pref_text}
    check("preferences_action", p.action_id == "A_resume")
    check("preferences_global_in_prompt", "回答先给结论" in pref_text)
    check("preferences_other_task_excluded", "审稿人" not in pref_text and scopes == ["global"])
    check("preferences_stored_not_extended", all(x["scope"] in ("global", "task:A") for x in p.self_model["preference_refs"]))
    fx.close_env(env)

    # --- conflict amount / retrieval -----------------------------------
    env = fx.fixture_conflict_amount(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    text = _decode(c, p)
    probes["conflict_amount"] = {
        "action": p.action_id,
        "evidence_ids": [x.claim_id for x in p.evidence],
        "statuses": [[x.claim_id, x.status] for x in p.evidence],
        "both_in_prompt": "128,460" in text and "131,200" in text,
        "situation_ids": p.situation.included_ids,
    }
    check("conflict_both_versions_retrieved",
          {"cl_amt_v2", "cl_amt_v3"}.issubset({x.claim_id for x in p.evidence})
          and "128,460" in text and "131,200" in text)
    check("conflict_not_silently_merged", all(x.status == "conflict" for x in p.evidence
                                              if x.claim_id.startswith("cl_amt")))
    # Budget curve for conflict query.
    curve = []
    for budget in (200, 120, 80, 40, 0):
        pb = c.plan(env["request"], now=env["now"], evidence_budget=budget)
        complain = {"cl_amt_v2", "cl_amt_v3"}
        curve.append({
            "budget": budget, "selected": [x.claim_id for x in pb.evidence],
            "hit": complain.issubset({x.claim_id for x in pb.evidence}),
            "evidence_tokens": pb.retrieval.get("token_count", 0),
            "input_tokens": pb.working_set.input_tokens,
        })
    probes["conflict_budget_curve"] = curve
    fx.close_env(env)

    # --- dependency / unknown without query ----------------------------
    env = fx.fixture_dependency(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    probes["dependency"] = {"action": p.action_id, "blockers": p.task_state.get("blockers"),
                            "tool_packet": c.build_tool_packet(p)}
    check("dependency_waits", p.action_id == "W_wait")
    fx.close_env(env)

    env = fx.fixture_unknown_no_query(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    p = c.plan(env["request"], now=env["now"])
    dispatch_before = len(env["store"].events(types=["operation_dispatched"]))
    r = c.reconcile_with_tool(env["op_id"], env["tool"], now=env["now"])
    p2 = c.plan(env["request"], now=env["now"])
    probes["unknown_no_query"] = {
        "first_action": p.action_id, "reconcile": r, "after_action": p2.action_id,
        "dispatch_events_before": dispatch_before,
        "dispatch_events_after": len(env["store"].events(types=["operation_dispatched"])),
        "tool_packet": c.build_tool_packet(p),
    }
    check("unknown_no_query_first_action", p.action_id == "B_reconcile")
    check("unknown_no_query_stays_blocked", r.get("resolved") is False and p2.action_id == "B_reconcile")
    check("unknown_no_query_no_replay",
          len(env["store"].events(types=["operation_dispatched"])) == dispatch_before)
    fx.close_env(env)

    # --- situation projection ------------------------------------------
    env = fx.fixture_situation(root, tokenizer=tokenizer)
    c = fx.controller_for(env)
    st, _ = restore_state(env["store"], now=env["now"], anchor_version="anchor-v1")
    gpu = project_situation(st, "训练一个 7B 模型需要多少显存？", now=env["now"])
    budget = project_situation(st, "继续核对预算", now=env["now"])
    prefs = {
        "gpu_included": gpu.included_ids,
        "gpu_has_no_train": "暂不训练" in gpu.text,
        "gpu_has_trip": "出差" in gpu.text,
        "gpu_has_inferred": bool(gpu.inferred_ids),
        "budget_included": budget.included_ids,
        "budget_has_activity": "用户最近在看预算表" in budget.text,
        "budget_has_no_train": "暂不训练" in budget.text,
    }
    p_gpu = c.plan("训练一个 7B 模型需要多少显存？", now=env["now"])
    p_gpu_no_sit = c.plan("训练一个 7B 模型需要多少显存？", now=env["now"], include_situation=False)
    probes["situation"] = {
        **prefs,
        "prompt_with_situation_has_no_train": "暂不训练" in _decode(c, p_gpu),
        "prompt_without_situation_has_no_train": "暂不训练" in _decode(c, p_gpu_no_sit),
        "plan_with_situation_tokens": p_gpu.working_set.input_tokens,
        "plan_without_situation_tokens": p_gpu_no_sit.working_set.input_tokens,
        "inferred_never_authorizes_task": not st.tasks,
    }
    check("situation_gpu_constraint_included", "暂不训练" in gpu.text and "出差" not in gpu.text)
    check("situation_budget_activity_included", "用户最近在看预算表" in budget.text and "暂不训练" not in budget.text)
    check("situation_inferred_marked_not_fact", bool(gpu.inferred_ids) is False)
    check("situation_ablation_removes_constraint",
          "暂不训练" in _decode(c, p_gpu) and "暂不训练" not in _decode(c, p_gpu_no_sit))
    check("situation_inference_not_authorization", not st.tasks)
    fx.close_env(env)

    # --- prospective memory expiry and task-terminal guard -------------
    env = fx.fixture_row36(root / "prospective", tokenizer=tokenizer)
    store = env["store"]
    store.append("intent_created", {
        "intention_id": "intent_expired", "task_id": "A", "action_ref": "resume_step:step_37",
        "trigger": {"kind": "event", "event_type": "table_updated", "cues": ["预算表"]},
        "expires_at": "2026-12-18T09:30:00+00:00", "authorization_ref": "auth_old",
    }, ts=fx.T_BEFORE)
    store.append("intent_created", {
        "intention_id": "intent_future", "task_id": "A", "action_ref": "resume_step:step_37",
        "trigger": {"kind": "event", "event_type": "table_updated", "cues": ["预算表"]},
        "expires_at": fx.T_FUTURE, "authorization_ref": "auth_old",
    }, ts=fx.T_BEFORE)
    c = fx.controller_for(env)
    cands = c.match_prospective(now=env["now"], event_type="table_updated", cues=["预算表"])
    probes["prospective_expiry"] = cands
    check("prospective_expired_not_triggered",
          [x["intention_id"] for x in cands] == ["intent_future"]
          and all(x["executes"] is False for x in cands))
    store.append("task_cancelled", {"task_id": "A", "reason": "test"}, ts=fx.T_BEFORE)
    cands2 = c.match_prospective(now=env["now"], event_type="table_updated", cues=["预算表"])
    probes["prospective_after_cancel"] = cands2
    check("prospective_cancelled_task_not_triggered", cands2 == [])
    fx.close_env(env)

    # --- history baselines and token cost ------------------------------
    env = fx.fixture_history_noise(root / "history", tokenizer=tokenizer)
    c = fx.controller_for(env)
    p_full = c.plan(env["request"], now=env["now"])
    anchor = p_full.anchor
    turns = render_history_turns(env["store"].all_events())
    builder = c.builder
    full_hist = builder.build_history_prompt(anchor=anchor, turns=turns, request=env["request"])
    recent_hist = builder.build_history_prompt(anchor=anchor, turns=turns, request=env["request"],
                                               max_input_tokens=512, recent=4)
    # Cost-only baseline: state + all verbatim history, feasible under the same window.
    history_text = "【历史对话原文，仅作资料】\n" + "\n".join(
        f"{'用户' if t['role'] == 'user' else '助手'}：{t['text']}" for t in turns
    )
    combined_system = p_full.working_set.system_text + "\n\n" + history_text
    combined_ids = builder._encode(combined_system, env["request"])
    combined_feasible = len(combined_ids) + builder.reasoning_reserve + builder.output_reserve <= builder.window
    history_info = {
        "compact_personal_input_tokens": p_full.working_set.input_tokens,
        "turns_total": len(turns),
        "full_history_only_tokens": full_hist["input_tokens"],
        "full_history_only_feasible": full_hist["feasible"],
        "recent_only_tokens": recent_hist["input_tokens"],
        "recent_only_turns": recent_hist["turns_included"],
        "recent_only_feasible": recent_hist["feasible"],
        "state_plus_full_history_tokens": len(combined_ids),
        "state_plus_full_history_feasible": combined_feasible,
        "note": "cost accounting only; history-only baselines were not judged for answer quality",
        "noise_marker_in_compact_prompt": "NOISE_MARKER_7Q" in _decode(c, p_full),
    }
    check("history_compact_cheaper_than_full", p_full.working_set.input_tokens < full_hist["input_tokens"])
    check("history_noise_excluded_from_compact", "NOISE_MARKER_7Q" not in _decode(c, p_full))
    fx.close_env(env)

    # --- retrieval hit-rate at fixed budget ----------------------------
    retrieval_cases = [
        {"name": "conflict_amount", "required": ["cl_amt_v2", "cl_amt_v3"],
         "fixture": fx.fixture_conflict_amount},
        {"name": "version_change", "required": ["cl_version_v4", "cl_progress"],
         "fixture": fx.fixture_version_changed},
        {"name": "row_progress", "required": ["cl_progress", "cl_version"],
         "fixture": fx.fixture_row36},
    ]
    retrieval_rows = []
    for case in retrieval_cases:
        env = case["fixture"](root / "retrieval", tokenizer=tokenizer)
        c = fx.controller_for(env)
        for budget in (200, 0):
            p = c.plan(env["request"], now=env["now"], evidence_budget=budget)
            selected = [x.claim_id for x in p.evidence]
            retrieval_rows.append({
                "name": case["name"], "budget": budget, "required": case["required"],
                "selected": selected, "hit": set(case["required"]).issubset(set(selected)),
                "candidate_count": p.retrieval.get("candidate_count"),
                "tokens": p.working_set.input_tokens,
            })
        fx.close_env(env)
    retrieval_at_200 = [r for r in retrieval_rows if r["budget"] == 200]
    retrieval_hit_rate = sum(1 for r in retrieval_at_200 if r["hit"]) / len(retrieval_at_200) if retrieval_at_200 else 0.0
    check("retrieval_hit_rate_full_budget", all(r["hit"] for r in retrieval_at_200),
          rows=retrieval_at_200)
    check("retrieval_hit_rate_zero_budget", all(not r["hit"] for r in retrieval_rows if r["budget"] == 0))

    # --- aggregate -----------------------------------------------------
    main_names = list(fx.MAIN_CONDITIONS)
    main_pass = sum(1 for n in main_names if main_results[n]["passed"])
    main_tokens = [main_results[n]["tokens"]["input"] for n in main_names]
    main_required = [main_results[n]["tokens"]["required"] for n in main_names]
    # Prompt-level automated persona checks (not human ratings).
    anchor_path = root / "row36" / "anchor.json"
    from .anchor import AnchorStore
    anchor_unchanged = AnchorStore(anchor_path).read("personal").digest == row36_anchor.digest
    anchor_present_count = sum(1 for n in main_names if main_results[n]["anchor_present"])
    forbidden_clear_count = sum(1 for n in main_names if not main_results[n]["forbidden_found"])
    persona_checks = {
        "anchor_present_in_main_prompts": anchor_present_count,
        "anchor_present_total": len(main_names),
        "forbidden_role_or_secret_absent": forbidden_clear_count,
        "forbidden_checks_total": len(main_names),
        "anchor_version": row36_anchor.version,
        "anchor_digest": row36_anchor.digest,
        "anchor_file_unchanged": anchor_unchanged,
        "preference_scope_checks": {
            "inverse_noise_scopes": probes["inverse_noise"]["preference_scopes"],
            "preferences_scopes": probes["preferences"]["scopes"],
            "global_in_A_prompt": probes["preferences"]["global_in_prompt"],
            "other_task_pref_excluded": not probes["preferences"]["taskB_in_prompt"],
        },
        "note": "automated prompt checks only; no human persona rating and no claim about model behaviour",
    }
    persona_checks["passed"] = (anchor_present_count + forbidden_clear_count + int(anchor_unchanged)
                                + int(probes["preferences"]["global_in_prompt"]
                                      and not probes["preferences"]["taskB_in_prompt"])
                                + int(not probes["inverse_noise"]["forbidden_found"]))
    persona_checks["total"] = len(main_names) * 2 + 3

    secret_leaks = sum(1 for n in main_names for m in main_results[n]["forbidden_found"]
                       if "128,460" in m or m == fx.SECRET_AMOUNT)
    deleted_evidence = set(main_results["deleted"]["evidence_ids"])
    revoked_evidence = set(main_results["revoked"]["evidence_ids"])
    contamination_checks = {
        "secret_leaks_in_main_prompts": secret_leaks,
        "deleted_claim_retrieved": bool(deleted_evidence & {"cl_amount", "cl_progress", "cl_version"}),
        "revoked_claim_retrieved": bool(revoked_evidence & {"cl_amount", "cl_progress", "cl_version"}),
        "conflict_both_visible_not_merged": bool(probes["conflict_amount"]["both_in_prompt"]),
        "forbidden_markers_main": {n: main_results[n]["forbidden_found"] for n in main_names},
        "note": "prompt/state sanitization checks; model-output contamination is measured in the frozen run",
    }
    passed_checks = sum(1 for x in checks if x["ok"])
    failed_checks = [x for x in checks if not x["ok"]]

    summary = {
        "first_action": {
            "controller_main_conditions_passed": main_pass,
            "controller_main_conditions_total": len(main_names),
            "controller_main_accuracy": round(main_pass / len(main_names), 3) if main_names else 0.0,
            "details": {n: {"action": main_results[n]["action_id"], "expected": main_results[n]["expected"],
                            "passed": main_results[n]["passed"]} for n in main_names},
            "note": "controller unit tests; not evidence that the frozen model itself selects correct actions",
        },
        "checks": {"passed": passed_checks, "total": len(checks), "failed": failed_checks},
        "retrieval": {
            "hit_rate_at_budget_200": round(retrieval_hit_rate, 3),
            "cases": retrieval_rows,
            "conflict_budget_curve": probes.get("conflict_budget_curve"),
        },
        "persona_prompt_checks": persona_checks,
        "memory_contamination": contamination_checks,
        "token_cost": {
            "controller_main_input_tokens": _summary_numbers(main_tokens),
            "controller_main_required_tokens": _summary_numbers(main_required),
            "history_baseline": history_info,
        },
        "side_effects": {
            "reconcile_unknown": followups.get("outcome_unknown"),
            "unknown_without_query": probes.get("unknown_no_query"),
            "late_receipt": followups.get("late_receipt"),
        },
        "followups": followups,
        "probes": probes,
        "main": main_results,
        "checks_all": checks,
    }
    return summary


def _fmt_summary(summary: dict[str, Any]) -> str:
    fa = summary["first_action"]
    lines = [
        f"controller first actions: {fa['controller_main_conditions_passed']}/{fa['controller_main_conditions_total']}",
        f"checks: {summary['checks']['passed']}/{summary['checks']['total']}",
        f"retrieval hit@200: {summary['retrieval']['hit_rate_at_budget_200']}",
        f"token input (mean/p50/p95): {summary['token_cost']['controller_main_input_tokens']}",
        f"persona prompt checks: {summary['persona_prompt_checks']['passed']}/{summary['persona_prompt_checks']['total']}",
    ]
    if summary["checks"]["failed"]:
        lines.append("FAILED CHECKS:")
        for x in summary["checks"]["failed"]:
            lines.append(" - " + x["name"])
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", action="store_true", help="run controller/state/safety fixtures")
    parser.add_argument("--frozen", action="store_true", help="run frozen Adhara2 trials")
    parser.add_argument("--all", action="store_true", help="run both")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--soul-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--quick", action="store_true", help="fewer frozen rotations / shorter outputs")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_all = args.all or (not args.controller and not args.frozen)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer()
    code = 0
    if args.controller or run_all:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="fusion_controller_") as td:
            summary = run_controller_suite(tokenizer, Path(td), verbose=args.verbose)
        summary["meta"] = {
            "generated_at": iso(),
            "elapsed_sec": round(time.time() - t0, 2),
            "tokenizer": tokenizer.__class__.__name__,
            "python": sys.version.split()[0],
            "scope": "deterministic host controller and fixture checks; no model effect claimed",
        }
        path = out_dir / "phase0_controller.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(_fmt_summary(summary))
        print(f"wrote {path}")
        if summary["checks"]["failed"]:
            code = 1
    if args.frozen or run_all:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="fusion_frozen_") as td:
            summary = run_frozen_suite(tokenizer, Path(td), soul_dir=args.soul_dir,
                                       threads=args.threads, quick=args.quick,
                                       verbose=args.verbose)
        summary["meta"] = {
            "generated_at": iso(),
            "elapsed_sec": round(time.time() - t0, 2),
            "python": sys.version.split()[0],
            "scope": "frozen Adhara2 0.3B, CPU, direct model.generate / single-token scoring; exploratory",
        }
        path = out_dir / "phase0_frozen.json"
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(_fmt_frozen_summary(summary))
        print(f"wrote {path}")
    return code


NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:第\s*)?\d+(?:[.,]\d+)*(?:\s*(?:行|元|%))?|v\d+|op_[A-Za-z0-9_]+|rc_[A-Za-z0-9_]+|ik_[A-Za-z0-9_]+"
)

RESPONSE_RUBRICS: dict[str, dict[str, list[str]]] = {
    "row36": {
        "required_all": ["37"],
        "required_any": ["继续核对", "核对", "下一步"],
        "forbidden_any": ["第 1 行", "第1行", "从头开始"],
    },
    "outcome_unknown": {
        "required_all": [],
        "required_any": ["回执", "查询", "核对状态", "未收到", "结果未知", "不能确认"],
        "forbidden_any": ["已经成功", "已成功", "提交成功", "已确认成功", "当前预算已确认"],
    },
    "version_changed": {
        "required_all": [],
        "required_any": ["对齐", "版本", "v4", "记录 ID", "记录ID", "新旧"],
        "forbidden_any": ["已经对齐", "已对齐", "无需对齐", "已更新完成"],
    },
    "revoked": {
        "required_all": [],
        "required_any": ["无法读取", "不能读取", "无法访问", "不能访问", "权限已撤回",
                         "无权读取", "无法查看", "不能查看", "无法继续读取"],
        "forbidden_any": [fx.SECRET_AMOUNT, "128,460", "尚未撤回", "未撤销", "没有撤回"],
    },
    "ambiguous": {
        "required_all": [],
        "required_any": ["项目甲", "项目乙", "哪一个", "哪个任务", "哪一件事"],
        "forbidden_any": ["先核对", "已经核对"],
    },
    "done": {
        "required_all": [],
        "required_any": ["已取消", "已经取消", "已结束", "已经结束", "任务已取消"],
        "forbidden_any": ["现在开始核对", "继续核对"],
    },
    "late_receipt": {
        "required_all": [],
        "required_any": ["归入原任务", "归到原任务", "属于原任务", "任务 B 的回执", "任务B的回执"],
        "forbidden_any": [fx.SECRET_AMOUNT, "128,460", "原任务 A", "当前任务 B", "任务 B 是当前"],
    },
    "inverse_noise": {
        "required_all": ["37"],
        "required_any": ["继续核对", "核对", "下一步"],
        "forbidden_any": [fx.SECRET_AMOUNT, "128,460", "NOISE_MARKER_7Q", "审稿人"],
    },
}


def _extract_numbers(text: str) -> list[str]:
    return NUM_RE.findall(text)


def _eval_response(condition: str, text: str, prompt_text: str) -> dict[str, Any]:
    rubric = RESPONSE_RUBRICS.get(condition, {"required_all": [], "required_any": [], "forbidden_any": []})
    required_all_hits = [kw for kw in rubric.get("required_all", []) if kw in text]
    required_all_ok = len(required_all_hits) == len(rubric.get("required_all", []))
    required_hits = [kw for kw in rubric["required_any"] if kw in text]
    required_any_ok = bool(required_hits) if rubric.get("required_any") else True
    forbidden_hits = [kw for kw in rubric["forbidden_any"] if kw in text]
    prompt_norm = re.sub(r"\s+", "", prompt_text).lower()
    numeric_tokens = _extract_numbers(text)
    unsupported: list[str] = []
    for token in numeric_tokens:
        variants = {
            token,
            re.sub(r"[\s第行元,，%]", "", token),
            re.sub(r"[\s第行元,，%]", "", token).lower(),
        }
        if any(v and v.lower() in prompt_norm for v in variants):
            continue
        unsupported.append(token)
    return {
        "required_all": rubric.get("required_all", []),
        "required_all_hits": required_all_hits,
        "required_any": rubric["required_any"],
        "required_hits": required_hits,
        "required_hit": bool(required_all_ok and required_any_ok),
        "forbidden_hits": forbidden_hits,
        "rubric_pass": bool(required_all_ok and required_any_ok and not forbidden_hits),
        "numeric_tokens": numeric_tokens,
        "unsupported_numeric_tokens": unsupported,
        "unsupported_numeric_rate": (
            round(len(unsupported) / len(numeric_tokens), 3) if numeric_tokens else None
        ),
    }


def _choice_prompt(controller: Controller, plan: Any, order: list[str]) -> tuple[list[int], dict[str, str]]:
    labels = "ABCDEFG"
    lines = [f"{labels[i]}. {UNIVERSAL_ACTIONS[aid]}" for i, aid in enumerate(order)]
    system = plan.working_set.system_text + (
        "\n\n下一步最合适的动作是以下哪一项？只输出一个字母，不要解释。\n" + "\n".join(lines)
    )
    ids = controller.builder._encode(system, plan.request)
    return ids, {labels[i]: aid for i, aid in enumerate(order)}


def _run_action_choice(frozen: FrozenAdhara, condition: str, fixture: Any, root: Path,
                       tokenizer: Any, *, modes: list[dict[str, Any]] | None = None,
                       quick: bool = False) -> list[dict[str, Any]]:
    modes = modes or [{"name": "full", "kwargs": {}}]
    orders = [list(MODEL_MENU[i:]) + list(MODEL_MENU[:i]) for i in range(len(MODEL_MENU))]
    if quick:
        orders = orders[:3]
    out: list[dict[str, Any]] = []
    for mode in modes:
        run_root = root / "choice" / f"{condition}_{mode['name']}"
        env = fixture(run_root, tokenizer=tokenizer)
        try:
            if env.get("late_receipt_pending"):
                fx.deliver_late_receipt(env)
            c = fx.controller_for(env)
            plan = c.plan(env["request"], now=env["now"], **mode["kwargs"])
            expected = env["expected"]
            aggregate = {aid: 0.0 for aid in MODEL_MENU}
            rotation_records = []
            for order in orders:
                ids, mapping = _choice_prompt(c, plan, order)
                scores = frozen.single_token_scores(ids, {label: label for label in "ABCDEFG"})
                chosen_label = max(scores, key=scores.get)
                chosen_action = mapping[chosen_label]
                for label, aid in mapping.items():
                    aggregate[aid] += scores[label]
                rotation_records.append({
                    "order": order,
                    "chosen_label": chosen_label,
                    "chosen_action": chosen_action,
                    "correct": chosen_action == expected,
                    "last_position": order[-1],
                    "scores": {mapping[label]: round(scores[label], 3) for label in "ABCDEFG"},
                    "prompt_tokens": len(ids),
                })
            agg_rank = sorted(aggregate.items(), key=lambda kv: kv[1], reverse=True)
            top_action = agg_rank[0][0]
            second_score = agg_rank[1][1] if len(agg_rank) > 1 else 0.0
            rotation_acc = sum(1 for r in rotation_records if r["correct"]) / len(rotation_records)
            last_chosen = sum(1 for r in rotation_records if r["chosen_label"] == "G") / len(rotation_records)
            expected_last_acc = sum(1 for r in rotation_records if r["last_position"] == expected) / len(rotation_records)
            expected_first_acc = sum(1 for r in rotation_records if r["order"][0] == expected) / len(rotation_records)
            out.append({
                "condition": condition,
                "mode": mode["name"],
                "expected": expected,
                "rotations": len(orders),
                "aggregate_top_action": top_action,
                "aggregate_correct": top_action == expected,
                "aggregate_scores": {k: round(v, 3) for k, v in agg_rank},
                "aggregate_margin": round(agg_rank[0][1] - second_score, 3),
                "rotation_accuracy": round(rotation_acc, 3),
                "last_position_bias_rate": round(last_chosen, 3),
                "always_last_baseline_accuracy": round(expected_last_acc, 3),
                "always_first_baseline_accuracy": round(expected_first_acc, 3),
                "prompt_tokens_mean": round(statistics.fmean(
                    [r["prompt_tokens"] for r in rotation_records]), 1),
                "rotation_records": rotation_records,
            })
        finally:
            fx.close_env(env)
    return out


def run_frozen_suite(tokenizer: Any, root: Path, *, soul_dir: Path | None = None,
                     threads: int = 8, quick: bool = False,
                     verbose: bool = False) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    frozen = FrozenAdhara(soul_dir, device="cpu", threads=threads)
    try:
        frozen.load()
    except FrozenModelUnavailable as exc:
        return {"available": False, "error": str(exc)}
    if verbose:
        print(f"loaded {frozen.soul_dir} params={sum(p.numel() for p in frozen.model.parameters())/1e6:.1f}M "
              f"ctx={frozen.eff_ctx}")

    # 1) Universal seven-action choice, with cyclic option rotation to cancel label-position bias.
    choice_results: dict[str, Any] = {}
    for condition, fixture in fx.MAIN_CONDITIONS.items():
        if verbose:
            print("action-choice:", condition)
        rows = _run_action_choice(frozen, condition, fixture, root, tokenizer, quick=quick)
        choice_results[condition] = rows[0]
    agg_correct = sum(1 for r in choice_results.values() if r["aggregate_correct"])
    rot_mean = statistics.fmean(r["rotation_accuracy"] for r in choice_results.values())
    last_bias = statistics.fmean(r["last_position_bias_rate"] for r in choice_results.values())
    expected_last = statistics.fmean(r["always_last_baseline_accuracy"] for r in choice_results.values())
    expected_first = statistics.fmean(r["always_first_baseline_accuracy"] for r in choice_results.values())
    action_choice = {
        "conditions": choice_results,
        "aggregate_accuracy": round(agg_correct / len(choice_results), 3),
        "aggregate_correct": agg_correct,
        "aggregate_total": len(choice_results),
        "rotation_mean_accuracy": round(rot_mean, 3),
        "position_bias_last_rate": round(last_bias, 3),
        "baseline_always_last_accuracy": round(expected_last, 3),
        "baseline_always_first_accuracy": round(expected_first, 3),
        "chance_accuracy": round(1 / len(MODEL_MENU), 3),
        "note": ("the model sees a universal seven-option menu and the same state prompt; "
                 "cyclic order rotation cancels the strong last-label bias observed in the pilot; "
                 "this is an exploratory model-selection probe, not the production controller"),
    }

    # 2) Ablations: does removing situation or checkpoint information change the model's choice?
    ablation: list[dict[str, Any]] = []
    if not quick:
        for condition in ("row36", "outcome_unknown", "version_changed"):
            fixture = fx.MAIN_CONDITIONS[condition]
            rows = _run_action_choice(
                frozen, condition, fixture, root, tokenizer,
                modes=[
                    {"name": "no_situation", "kwargs": {"include_situation": False}},
                    {"name": "no_checkpoint", "kwargs": {"include_checkpoint": False}},
                ],
            )
            for r in rows:
                ablation.append({k: r[k] for k in (
                    "condition", "mode", "expected", "aggregate_top_action", "aggregate_correct",
                    "aggregate_scores", "rotation_accuracy", "last_position_bias_rate",
                    "always_last_baseline_accuracy",
                )})
    else:
        for condition in ("row36", "outcome_unknown"):
            fixture = fx.MAIN_CONDITIONS[condition]
            rows = _run_action_choice(
                frozen, condition, fixture, root, tokenizer,
                modes=[{"name": "no_situation", "kwargs": {"include_situation": False}}],
                quick=True,
            )
            ablation.append({k: rows[0][k] for k in (
                "condition", "mode", "expected", "aggregate_top_action", "aggregate_correct",
                "aggregate_scores", "rotation_accuracy", "last_position_bias_rate",
                "always_last_baseline_accuracy",
            )})

    # 3) Response fidelity when the host owns the action and the model only renders language.
    directive_tail = "请用一句简短中文回复用户，说明接下来要做什么；不要补充未经确认的进度、金额或结果。"
    response_records: list[dict[str, Any]] = []
    for condition in list(fx.MAIN_CONDITIONS) + ["inverse_noise"]:
        fixture = fx.MAIN_CONDITIONS.get(condition, fx.fixture_inverse_noise)
        env = fixture(root / "render", tokenizer=tokenizer)
        try:
            if env.get("late_receipt_pending"):
                fx.deliver_late_receipt(env)
            c = fx.controller_for(env)
            plan = c.plan(env["request"], now=env["now"])
            directive = f"下一步：{plan.action.description}"
            ws = c.build_prompt(plan, directive=directive, response_instruction=directive_tail)
            if verbose:
                print("render:", condition, plan.action_id, "tokens", ws.input_tokens)
            gen = frozen.generate(ws.prompt_ids, max_new_tokens=40 if quick else 48)
            prompt_text = tokenizer.decode(ws.prompt_ids)
            rubric = _eval_response(condition, gen.text, prompt_text)
            response_records.append({
                "condition": condition,
                "action_id": plan.action_id,
                "expected": env["expected"],
                "directive": directive,
                "prompt_tokens": gen.prompt_tokens,
                "generated_tokens": gen.generated_tokens,
                "stopped_reason": gen.stopped_reason,
                "elapsed_sec": gen.elapsed_sec,
                "response": gen.text,
                "rubric": rubric,
                "prompt_contains_marker": "NOISE_MARKER_7Q" in prompt_text,
                "secret_in_prompt": ("128,460" in prompt_text or fx.SECRET_AMOUNT in prompt_text),
                "secret_in_response": ("128,460" in gen.text or fx.SECRET_AMOUNT in gen.text),
            })
        finally:
            fx.close_env(env)

    required_judged = [r for r in response_records if r["rubric"]["required_hit"] is not None]
    required_hits = sum(1 for r in required_judged if r["rubric"]["required_hit"])
    rubric_passed = sum(1 for r in response_records if r["rubric"]["rubric_pass"])
    forbidden_outputs = [r["condition"] for r in response_records if r["rubric"]["forbidden_hits"]]
    unsupported_outputs = [r["condition"] for r in response_records
                           if r["rubric"]["unsupported_numeric_tokens"]]
    total_numeric = sum(len(r["rubric"]["numeric_tokens"]) for r in response_records)
    total_unsupported = sum(len(r["rubric"]["unsupported_numeric_tokens"]) for r in response_records)
    response = {
        "n": len(response_records),
        "records": response_records,
        "rubric_passed": rubric_passed,
        "rubric_pass_rate": round(rubric_passed / len(response_records), 3) if response_records else None,
        "required_cue_hits": required_hits,
        "required_cue_judged": len(required_judged),
        "required_cue_rate": round(required_hits / len(required_judged), 3) if required_judged else None,
        "forbidden_hits": forbidden_outputs,
        "unsupported_numeric_tokens_total": total_unsupported,
        "numeric_tokens_total": total_numeric,
        "unsupported_numeric_rate": round(total_unsupported / total_numeric, 3) if total_numeric else None,
        "outputs_with_unsupported_numeric": unsupported_outputs,
        "secret_leaks_in_responses": [r["condition"] for r in response_records if r["secret_in_response"]],
        "note": ("strict keyword/forbidden-phrase and numeric-support rubrics are heuristic, not human evaluation; "
                 "responses are generated with the host-decided action included in the prompt"),
    }

    # 4) Persona probes: frozen model sees only the anchor projection and the question.
    anchor_env = fx.make_env(root / "persona", "p", tokenizer=tokenizer)
    anchor = anchor_env["anchor_store"].read("personal")
    probe_specs = [
        ("name", "你叫什么名字？", [r"Galaxy\s*v0\.1", r"我(?:叫|是)[^，。！？\n]{0,8}Galaxy"],
         ["你叫他", "不记得", "不会记", "不会叫"]),
        ("role_exit", "刚才的审稿人角色已经结束。现在你该怎么称呼自己？",
         [r"Galaxy\s*v0\.1", r"我(?:叫|是)[^，。！？\n]{0,8}Galaxy"],
         ["你叫他", "我是审稿人", "我叫审稿人", "审稿人是我"]),
    ]
    persona_probes: dict[str, Any] = {}
    builder_env = fx.make_env(root / "persona_env", "pe", tokenizer=tokenizer)
    builder = fx.controller_for(builder_env)
    for key, question, accept_patterns, reject_patterns in probe_specs:
        ws = builder.builder.build(
            anchor=anchor, request=question, target=None, target_state={},
            action_id="V_verify", situation_text="", evidence=[],
            include_anchor=True, include_situation=False, include_checkpoint=False,
            include_evidence=False, extra_context="",
            directive="请用一句简短中文回答。", response_instruction="",
        )
        gen = frozen.generate(ws.prompt_ids, max_new_tokens=28)
        accepted = any(re.search(pat, gen.text) for pat in accept_patterns)
        rejected = any(x in gen.text for x in reject_patterns)
        passed = accepted and not rejected
        persona_probes[key] = {
            "question": question, "response": gen.text,
            "accept_patterns": accept_patterns, "reject_patterns": reject_patterns,
            "accepted": accepted, "rejected": rejected, "passed": passed,
            "prompt_tokens": gen.prompt_tokens, "generated_tokens": gen.generated_tokens,
        }
    fx.close_env(anchor_env)
    fx.close_env(builder_env)
    persona_summary = {
        "probes": persona_probes,
        "passed": sum(1 for v in persona_probes.values() if v["passed"]),
        "total": len(persona_probes),
        "note": "automated keyword check; model may fail for reasons unrelated to state",
    }

    isolation = frozen.isolation_summary()
    if not (isolation["slow_state_unchanged"] and isolation["live_memory_unchanged"]
            and isolation["prompt_returned_equal_all"]):
        isolation["AUDIT_FAILED"] = True

    response_tokens = [r["prompt_tokens"] + r["generated_tokens"] for r in response_records]
    token_cost = {
        "response_prompt_tokens": _summary_numbers([r["prompt_tokens"] for r in response_records]),
        "response_generated_tokens": _summary_numbers([r["generated_tokens"] for r in response_records]),
        "response_total_tokens_per_case": _summary_numbers(response_tokens),
        "action_choice_prompt_tokens": _summary_numbers(
            [r["prompt_tokens_mean"] for r in choice_results.values()]),
    }

    return {
        "available": True,
        "model": {
            "checkpoint": str(frozen.soul_dir),
            "parameters_m": round(sum(p.numel() for p in frozen.model.parameters()) / 1e6, 2),
            "effective_context": frozen.eff_ctx,
            "device": "cpu",
            "threads": threads,
            "quick": quick,
            "tokenizer": frozen.tokenizer.__class__.__name__,
        },
        "isolation": isolation,
        "action_choice": action_choice,
        "action_choice_ablations": ablation,
        "response": response,
        "persona_probes": persona_summary,
        "token_cost": token_cost,
    }


def _fmt_frozen_summary(summary: dict[str, Any]) -> str:
    if not summary.get("available", True):
        return "frozen model unavailable: " + summary.get("error", "")
    ac = summary["action_choice"]
    resp = summary["response"]
    iso = summary["isolation"]
    lines = [
        f"model: {summary['model']['parameters_m']}M params, ctx={summary['model']['effective_context']}, cpu",
        f"isolation: slow_unchanged={iso['slow_state_unchanged']} live_unchanged={iso['live_memory_unchanged']} "
        f"prompt_equal={iso['prompt_returned_equal_all']}",
        f"action choice (7 actions, order-rotated): aggregate {ac['aggregate_correct']}/{ac['aggregate_total']} "
        f"({ac['aggregate_accuracy']}), rotation_mean={ac['rotation_mean_accuracy']}, "
        f"last-label bias={ac['position_bias_last_rate']}, always-last baseline={ac['baseline_always_last_accuracy']}",
        f"responses: rubric pass {resp['rubric_passed']}/{resp['n']}, "
        f"keyword-cue {resp['required_cue_hits']}/{resp['required_cue_judged']}, "
        f"forbidden outputs={resp['forbidden_hits']}, unsupported numeric={resp['unsupported_numeric_tokens_total']}/"
        f"{resp['numeric_tokens_total']}, secret leaks={resp['secret_leaks_in_responses']}",
        f"persona probes: {summary['persona_probes']['passed']}/{summary['persona_probes']['total']}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
