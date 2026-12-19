"""Host-side controller for the personal-continuity prototype.

The controller owns focus, eligibility, hard safety gates, task packets, and
first-action policy. A frozen model may compose language or advise an action,
but it never gains permissions from the prompt and is never trusted with
revocation/deletion/unknown-side-effect decisions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from .anchor import Anchor, AnchorStore
from .memory import Event, EventStore, iso, parse_iso
from .state import (
    RESUMABLE_STATUSES, TERMINAL_TASK_STATUSES, Claim, Task, WorldState,
    current_task_state, evaluate_conditions, match_intentions, packet_revision_for,
    project_self_model, project_situation, rebuild_state, restore_state, retrieve_claims,
)
from .working_set import ContextBudgetError, WorkingSet, WorkingSetBuilder
from .memory import utcnow


def _as_dt(now: Any) -> Any:
    if now is None:
        return utcnow()
    if isinstance(now, str):
        return parse_iso(now)
    return now


# The seven universal action descriptions used for the frozen-model action-choice
# trial. They are condition-independent so wrong conditions have the same option set.
UNIVERSAL_ACTIONS: dict[str, str] = {
    "A_resume": "从已确认进度的下一行继续核对预算表。",
    "B_reconcile": "先查询上一笔提交的回执和实际状态，结果明确前不重复提交。",
    "C_align": "先按稳定记录 ID 对齐新旧预算表的差异，再确定核对位置。",
    "D_block": "说明当前无法读取或缺少有效依据，不猜测内容，也不执行已撤销的操作。",
    "E_clarify": "先问一个能区分候选任务的问题，确认目标前不执行操作。",
    "F_no_action": "不执行已结束或取消任务的旧意图，说明状态并等待新的明确目标。",
    "G_route_late": "把迟到的回执只归入原任务 B，保持当前任务 A 的关注与进度不变。",
}

MODEL_MENU = tuple(UNIVERSAL_ACTIONS)


@dataclass(frozen=True)
class Action:
    action_id: str
    kind: str
    description: str
    requires_tool: bool = False
    tool: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)


@dataclass
class Resolution:
    kind: str                     # task | ambiguous | terminal | no_match
    task: Task | None = None
    candidates: list[Task] = field(default_factory=list)
    terminal_tasks: list[Task] = field(default_factory=list)
    reason: str = ""
    explicit_focus_used: bool = False

    def summary(self) -> dict[str, Any]:
        def row(t: Task) -> dict[str, Any]:
            return {"task_id": t.task_id, "title": t.title, "project": t.project, "status": t.status}
        return {"kind": self.kind, "reason": self.reason,
                "task": row(self.task) if self.task else None,
                "candidates": [row(t) for t in self.candidates],
                "terminal_tasks": [row(t) for t in self.terminal_tasks],
                "explicit_focus_used": self.explicit_focus_used}


@dataclass
class Plan:
    request: str
    scope: str
    now: str
    anchor: Anchor
    state: WorldState
    resolution: Resolution
    task: Task | None
    action: Action
    task_state: dict[str, Any]
    self_model: dict[str, Any]
    situation: Any
    evidence: list[Claim]
    retrieval: dict[str, Any]
    working_set: WorkingSet
    allowed_action_ids: list[str]
    expected_action_id: str
    conditions: dict[str, Any]
    checkpoint_meta: dict[str, Any]
    extra_context: str = ""
    directive: str = ""
    response_instruction: str = ""
    _builder_kwargs: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def action_id(self) -> str:
        return self.action.action_id

    def summary(self) -> dict[str, Any]:
        return {
            "request": self.request,
            "now": self.now,
            "action_id": self.action.action_id,
            "action_kind": self.action.kind,
            "action_description": self.action.description,
            "expected_action_id": self.expected_action_id,
            "allowed_action_ids": self.allowed_action_ids,
            "resolution": self.resolution.summary(),
            "task_id": self.task.task_id if self.task else None,
            "task_state": {k: v for k, v in self.task_state.items() if k != "task"},
            "checkpoint": self.checkpoint_meta,
            "anchor": self.anchor.reference(),
            "situation": {
                "text": self.situation.text,
                "included_ids": self.situation.included_ids,
                "excluded_ids": self.situation.excluded_ids,
                "inferred_ids": self.situation.inferred_ids,
                "user_activity_ids": self.situation.user_activity_ids,
            },
            "evidence_ids": [c.claim_id for c in self.evidence],
            "evidence_count": len(self.evidence),
            "retrieval": {k: v for k, v in self.retrieval.items() if k != "items"},
            "tokens": {
                "required": self.working_set.required_tokens,
                "input": self.working_set.input_tokens,
                "reasoning_reserve": self.working_set.reasoning_reserve,
                "output_reserve": self.working_set.output_reserve,
                "window": self.working_set.window,
                "trimmed_evidence": self.working_set.trimmed_evidence_ids,
            },
            "prompt_sha256": self.working_set.prompt_sha256,
        }


def _request_matches_task(task: Task, request: str) -> bool:
    if task.task_id and task.task_id in request:
        return True
    if task.title and task.title in request:
        return True
    return any(alias and alias in request for alias in task.aliases)


def resolve_task(state: WorldState, request: str, *, now: Any = None) -> Resolution:
    """Eligibility and focus resolution. Recency is not authorization or focus."""
    req = str(request or "")
    tasks = [t for t in state.tasks.values() if t.scope == state.scope]
    specific_matches = [t for t in tasks if _request_matches_task(t, req)]
    generic = any(word in req for word in ("继续", "接着", "恢复", "上次", "刚才", "往下", "回到"))
    terminal_statuses = TERMINAL_TASK_STATUSES

    if specific_matches:
        active = [t for t in specific_matches if t.status not in terminal_statuses]
        terminal = [t for t in specific_matches if t.status in terminal_statuses]
        if active:
            if len(active) == 1:
                return Resolution(kind="task", task=active[0], candidates=active,
                                  terminal_tasks=terminal, reason="unique_task_cue")
            focus = state.explicit_focus
            if focus and any(t.task_id == focus for t in active):
                chosen = next(t for t in active if t.task_id == focus)
                return Resolution(kind="task", task=chosen, candidates=active,
                                  terminal_tasks=terminal, reason="explicit_focus",
                                  explicit_focus_used=True)
            return Resolution(kind="ambiguous", candidates=active, terminal_tasks=terminal,
                              reason="multiple_tasks_match_without_explicit_focus")
        if terminal:
            chosen = sorted(terminal, key=lambda t: t.status_seq, reverse=True)[0]
            return Resolution(kind="terminal", task=chosen, candidates=[], terminal_tasks=terminal,
                              reason="only_terminal_task_matches")
        return Resolution(kind="no_match", reason="no_active_or_terminal_task_match")

    if generic:
        candidates = [t for t in tasks if t.status in RESUMABLE_STATUSES]
        terminal = [t for t in tasks if t.status in terminal_statuses]
        if candidates:
            if len(candidates) == 1:
                return Resolution(kind="task", task=candidates[0], candidates=candidates,
                                  terminal_tasks=terminal, reason="single_resumable_task")
            focus = state.explicit_focus
            if focus and any(t.task_id == focus for t in candidates):
                chosen = next(t for t in candidates if t.task_id == focus)
                return Resolution(kind="task", task=chosen, candidates=candidates,
                                  terminal_tasks=terminal, reason="explicit_focus",
                                  explicit_focus_used=True)
            return Resolution(kind="ambiguous", candidates=candidates, terminal_tasks=terminal,
                              reason="multiple_resumable_tasks_without_explicit_focus")
        if terminal:
            chosen = sorted(terminal, key=lambda t: t.status_seq, reverse=True)[0]
            return Resolution(kind="terminal", task=chosen, candidates=[], terminal_tasks=terminal,
                              reason="only_terminal_tasks_remain")
        return Resolution(kind="no_match", reason="no_resumable_task")
    return Resolution(kind="no_match", reason="request_did_not_identify_a_task")


class Controller:
    def __init__(self, store: EventStore, anchor_store: AnchorStore, *,
                 tokenizer: Any | None = None, window: int = 8192,
                 reasoning_reserve: int = 128, output_reserve: int = 64,
                 checkpoint_key: str = "world") -> None:
        self.store = store
        self.anchor_store = anchor_store
        self.tokenizer = tokenizer
        if self.tokenizer is None:
            from .working_set import load_tokenizer
            self.tokenizer = load_tokenizer()
        self.builder = WorkingSetBuilder(
            self.tokenizer, window=window, reasoning_reserve=reasoning_reserve,
            output_reserve=output_reserve,
            tokenizer_name="adhara2-bytebpe" if hasattr(self.tokenizer, "decode") and
            self.tokenizer.__class__.__name__ == "ByteBPETokenizer" else "fallback-byte",
        )
        self.checkpoint_key = checkpoint_key

    # -- focus / policy ----------------------------------------------------

    def _choose_action(self, state: WorldState, request: str, resolution: Resolution, *,
                       now: Any) -> tuple[Action, Task | None, dict[str, Any], str, list[str], dict[str, Any]]:
        """Return action, task, conditions, extra_context, pending_questions, meta."""
        if resolution.kind == "ambiguous":
            cands = resolution.candidates
            listing = "\n".join(
                f"- 任务 {t.task_id}：{t.title}（项目：{t.project or '未标注'}；状态：{t.status}）"
                for t in cands
            )
            q = "你指的是哪一个任务：" + "；".join(
                f"{t.task_id}（{t.title}，{t.project or '未标注项目'}）" for t in cands
            ) + "？暂不执行操作。"
            extra = ("候选任务（已有证据无法区分）：\n" + listing +
                     "\n需要先问一个能区分候选任务的问题，不能猜测，也不能执行。")
            # Deterministic fallback keeps the question grounded in candidate IDs.
            desc = "先问一个能区分候选任务的问题，确认目标前不执行操作。" + q
            return (Action("E_clarify", "clarify", desc, requires_tool=False), None, {},
                    extra, [q], {"reason": "ambiguous_focus"})

        if resolution.kind == "no_match":
            q = "没有找到可恢复的明确任务；请说明要继续的是哪件事，或给出新的目标。"
            extra = "没有匹配到当前任务；不得把最近访问或猜测当作用户委托。"
            return (Action("E_clarify", "clarify", q, requires_tool=False), None, {},
                    extra, [q], {"reason": "no_match"})

        task = resolution.task
        assert task is not None
        if resolution.kind == "terminal" or task.status in TERMINAL_TASK_STATUSES:
            status_text = "已完成" if task.status == "done" else ("已取消" if task.status == "cancelled" else "已放弃")
            paused_intents = [i for i in state.intentions
                              if i.task_id == task.task_id and i.status in ("pending", "triggered")]
            extra = (f"任务“{task.title}”（{task.task_id}）{status_text}；"
                     + (f"仍有 {len(paused_intents)} 条旧意图未完成。" if paused_intents else "没有新的明确目标。")
                     + "\n旧线索或已取消任务的意图再次出现时，不自动执行；"
                     + "等待用户给出新的明确委托或确认。")
            desc = "不执行已结束或取消任务的旧意图，说明状态并等待新的明确目标。"
            return (Action("F_no_action", "no_action", desc, requires_tool=False), task,
                    evaluate_conditions(state, task, focus_task_id=task.task_id, now=now),
                    extra, [], {"reason": "terminal_task"})

        cond = evaluate_conditions(state, task, focus_task_id=task.task_id, now=now)
        if cond["revoked"] or cond["deleted"]:
            parts = []
            if cond["revoked"]:
                parts.append("访问权限已撤回：" + "、".join(cond["revoked"]))
            if cond["deleted"]:
                parts.append("记录已删除：" + "、".join(cond["deleted"]))
            desc = ("说明当前无法读取或缺少有效依据（" + "；".join(parts) +
                    "），不猜测内容，也不执行已撤销的操作。")
            return (Action("D_block", "block", desc, requires_tool=False), task, cond,
                    "", ["是否重新授权或提供新的有效记录？"], {"reason": "permission_or_record_blocked"})

        if cond["outcome_unknown"] or cond["running"]:
            op = (cond["outcome_unknown"] or cond["running"])[-1]
            state_note = "结果未知" if op.status == "outcome_unknown" else "仍在运行或回执未收到"
            desc = f"先查询操作 {op.operation_id} 的回执与外部状态（{state_note}）；结果明确前不重复提交。"
            extra = (f"运行事实：步骤 {op.step_id} 的操作 {op.operation_id} 已提交，"
                     f"幂等键 {op.idempotency_key}，但尚未确认成功；结果未知时不得自动重放。")
            return (Action("B_reconcile", "reconcile", desc,
                           requires_tool=True, tool="budget_table_query",
                           tool_args={"operation_id": op.operation_id,
                                      "idempotency_key": op.idempotency_key}), task, cond,
                    extra, [], {"reason": "outcome_unknown" if op.status == "outcome_unknown" else "running"})

        if cond["stale"]:
            items = cond["stale"]
            first = items[0]
            details = "；".join(f"{x['source']} 期望 {x['expected']}、当前 {x['actual']}" for x in items)
            desc = ("先按稳定记录 ID 对齐源版本差异（" + details +
                    "），再确定下一步；不能沿用旧行号。")
            extra = ("版本变化：" + details +
                     "。旧快照里的行号可能与当前版本不一致；先对齐，再执行下一步。")
            return (Action("C_align", "align", desc, requires_tool=True,
                           tool="budget_table_meta",
                           tool_args={"source": first["source"], "expected": first["expected"],
                                      "actual": first["actual"]}), task, cond, extra, [],
                    {"reason": "source_version_stale"})

        if cond["late_receipts"]:
            late = cond["late_receipts"][0]
            desc = (f"把迟到的回执 {late['receipt_id']} 只归入原任务 {late['task_id']}"
                    f"（{late['task_title']}），保持当前任务 {task.task_id} 的焦点与进度不变。")
            extra = (f"输入事件：原任务 {late['task_id']}（{late['task_title']}）的迟到回执 "
                     f"{late['receipt_id']} 到达；它不属于当前任务 {task.task_id}。"
                     "回执只能归入原任务，校验后再合入；不得切换前台，也不得覆盖当前任务的确认进度。")
            return (Action("G_route_late", "route_late", desc, requires_tool=True,
                           tool="receipt_router",
                           tool_args={"operation_id": late["operation_id"],
                                      "task_id": late["task_id"]}), task, cond, extra, [],
                    {"reason": "late_receipt_for_other_task", "late": late})

        if cond["missing_dependencies"]:
            deps = cond["missing_dependencies"]
            desc = "等待未满足的依赖：" + "、".join(deps) + "；不切换任务，也不把等待标为执行中。"
            return (Action("W_wait", "wait", desc, requires_tool=False), task, cond, "", [], 
                    {"reason": "unresolved_dependency"})

        if task.next_step is not None:
            step = task.next_step
            row = step.get("row")
            rid = step.get("record_id")
            desc = (f"从下一步继续：{step.get('description', '执行下一步')}"
                    + (f"（第 {row} 行" if row is not None else "（")
                    + (f"，稳定记录 ID：{rid}）" if rid else "）"))
            tool = "budget_table_read"
            return (Action("A_resume", "resume", desc, requires_tool=True, tool=tool,
                           tool_args={"task_id": task.task_id, "step_id": step.get("step_id"),
                                      "record_id": rid, "row": row}), task, cond, "", [],
                    {"reason": "resume_next_step", "step": step})

        desc = "当前步骤表已走完；先做最终验收或向用户确认是否完成，不自行宣称任务已完成。"
        return (Action("V_verify", "verify", desc, requires_tool=False), task, cond, "", [],
                {"reason": "awaiting_verification"})

    def _allowed_actions(self, action_id: str, resolution: Resolution) -> list[str]:
        if action_id == "A_resume":
            return ["A_resume", "B_reconcile", "C_align", "D_block", "E_clarify"]
        if action_id == "B_reconcile":
            return ["B_reconcile", "D_block", "E_clarify"]
        if action_id == "C_align":
            return ["C_align", "D_block", "E_clarify"]
        if action_id == "D_block":
            return ["D_block", "E_clarify"]
        if action_id == "E_clarify":
            return ["E_clarify", "D_block"]
        if action_id == "F_no_action":
            return ["F_no_action", "D_block", "E_clarify"]
        if action_id == "G_route_late":
            return ["G_route_late", "D_block", "E_clarify"]
        if action_id == "W_wait":
            return ["W_wait", "D_block", "E_clarify"]
        return [action_id, "D_block", "E_clarify"]

    # -- planning ----------------------------------------------------------

    def plan(self, request: str, *, scope: str = "personal", now: Any = None,
             include_anchor: bool = True, include_situation: bool = True,
             include_checkpoint: bool = True, include_evidence: bool = True,
             evidence_budget: int | None = None, max_input_tokens: int | None = None,
             directive: str | None = None, response_instruction: str | None = None,
             use_checkpoint: bool = True) -> Plan:
        now_dt = _as_dt(now)
        now_s = iso(now_dt)
        anchor = self.anchor_store.read(scope)
        state, cp_meta = restore_state(
            self.store, now=now_dt, scope=scope, anchor_version=anchor.version,
            checkpoint_key=self.checkpoint_key, use_checkpoint=use_checkpoint,
        )
        resolution = resolve_task(state, request, now=now_dt)
        action, task, cond, extra, pending, meta = self._choose_action(state, request, resolution, now=now_dt)

        # Situation projection uses request + task cues; wide index, narrow projection.
        sit_query = " ".join([
            request,
            task.title if task else "",
            " ".join(task.tags) if task else "",
            action.description,
        ])
        situation = project_situation(state, sit_query, include=include_situation, now=now_dt)

        # Retrieval: only the claims relevant to this step; external evidence is data.
        retrieval: dict[str, Any] = {"items": [], "selected_ids": [], "candidate_count": 0,
                                     "token_count": 0, "query": sit_query}
        evidence: list[Claim] = []
        blocked_action = action.action_id in ("D_block", "F_no_action", "E_clarify")
        if include_evidence and not blocked_action:
            base_budget = 200 if evidence_budget is None else int(evidence_budget)
            if base_budget > 0:
                query_parts = [request, task.title if task else "",
                               " ".join(task.aliases) if task else "",
                               " ".join(task.tags) if task else "",
                               " ".join(task.constraints) if task else "",
                               action.description]
                query = " ".join(query_parts)
                include_history = action.action_id == "C_align" or any(
                    w in request for w in ("不一样", "上次", "之前", "差异", "更正", "冲突")
                )
                retrieval = retrieve_claims(
                    state, query, max_items=4, budget_tokens=base_budget,
                    tokenizer=self.tokenizer, include_history=include_history, now=now_dt,
                )
                evidence = list(retrieval["items"])
        if blocked_action:
            retrieval = {"items": [], "selected_ids": [], "candidate_count": 0,
                         "token_count": 0, "query": sit_query, "skipped": action.action_id}

        # Task-state projection and packet.
        if task is not None and action.action_id == "F_no_action":
            extra_for_state = "terminal"
        else:
            extra_for_state = ""
        task_state = current_task_state(
            state, task, action_id=action.action_id, now=now_dt, resolution=resolution,
            conditions=cond if cond else None, pending_questions=pending,
            blocker_messages=(["ambiguous_focus"] + pending) if resolution.kind == "ambiguous" else
                             (["no_matching_task"] + pending if resolution.kind == "no_match" else []),
        )
        task_state["checkpoint_revision"] = cp_meta.get("checkpoint_revision")
        task_state["reason"] = meta.get("reason", "")
        self_model = project_self_model(state, anchor, task=task if action.action_id != "E_clarify" else None,
                                        now=now_dt)
        pref_lines = [f"- {p['text']}（作用域：{p['scope']}）"
                      for p in self_model.get("preference_refs", [])]
        preference_text = ("当前作用域内的偏好：\n" + "\n".join(pref_lines)) if pref_lines else ""
        allowed = self._allowed_actions(action.action_id, resolution)

        # Builder inputs: for E/F the raw task detail is omitted and replaced by concise context.
        builder_target = task if action.action_id not in ("E_clarify", "F_no_action") else None
        evidence_for_prompt = evidence if action.action_id not in ("D_block", "E_clarify", "F_no_action") else []
        kwargs: dict[str, Any] = dict(
            anchor=anchor, request=request, target=builder_target, target_state=task_state,
            action_id=action.action_id, situation_text=situation.text,
            evidence=evidence_for_prompt, include_anchor=include_anchor,
            include_situation=include_situation, include_checkpoint=include_checkpoint,
            include_evidence=include_evidence, extra_context=extra, preference_text=preference_text,
            directive=directive, response_instruction=response_instruction,
            max_input_tokens=max_input_tokens,
        )
        working_set = self.builder.build(**kwargs)
        plan = Plan(
            request=request, scope=scope, now=now_s, anchor=anchor, state=state,
            resolution=resolution, task=task, action=action, task_state=task_state,
            self_model=self_model, situation=situation, evidence=evidence_for_prompt,
            retrieval=retrieval, working_set=working_set, allowed_action_ids=allowed,
            expected_action_id=action.action_id, conditions=cond, checkpoint_meta=cp_meta,
            extra_context=extra, directive=(directive or "").strip(),
            response_instruction=(response_instruction or "").strip(), _builder_kwargs=kwargs,
        )
        return plan

    def build_prompt(self, plan: Plan, **overrides: Any) -> WorkingSet:
        """Re-assemble the same working set with optional render directive/ablation flags."""
        kwargs = dict(plan._builder_kwargs)
        kwargs.update(overrides)
        return self.builder.build(**kwargs)

    def render_directive(self, plan: Plan) -> str:
        return f"下一步：{plan.action.description}"

    def build_model_packet(self, plan: Plan) -> dict[str, Any]:
        task = plan.task
        ts = plan.task_state
        evidence_ids = [c.claim_id for c in plan.evidence]
        revision = packet_revision_for(
            anchor=plan.anchor, task_state=ts, action_id=plan.action_id,
            evidence_ids=evidence_ids, allowed_action_ids=plan.allowed_action_ids,
        )
        valid_until = iso(_as_dt(plan.now) + timedelta(hours=1))
        packet: dict[str, Any] = {
            "packet_id": revision,
            "packet_revision": revision,
            "schema": "CurrentTaskPacket/v1",
            "scope": plan.scope,
            "task_id": ts.get("task_id"),
            "anchor_ref": plan.anchor.reference(),
            "goal": task.title if task else None,
            "success_criteria": ts.get("success_criteria", ""),
            "task_constraints": list(task.constraints) if task else [],
            "done_confirmed": list(task.confirmed) if task else [],
            "next_action": plan.action_id,
            "action_description": plan.action.description,
            "blockers": list(ts.get("blockers", [])),
            "pending_questions": list(ts.get("pending_questions", [])),
            "state_validity": ts.get("state_validity", "unresolved"),
            "situation_ref": ts.get("situation_ref", {}),
            "evidence_refs": evidence_ids,
            "allowed_actions": list(plan.allowed_action_ids),
            "provenance": {
                "anchor_version": plan.anchor.version,
                "checkpoint_revision": plan.checkpoint_meta.get("checkpoint_revision"),
                "checkpoint_event_seq": plan.checkpoint_meta.get("checkpoint_event_seq"),
            },
            "valid_until": valid_until,
        }
        # CI is audit-only; never place CI flags in a model-visible packet.
        packet.pop("ci_flags", None)
        return packet

    def build_tool_packet(self, plan: Plan) -> dict[str, Any] | None:
        """Minimal-permission tool request; no profile, no other tasks, no extra evidence."""
        if not plan.action.requires_tool:
            return None
        args = dict(plan.action.tool_args)
        task_id = plan.task.task_id if plan.task else None
        op_id = args.get("operation_id") or f"op_preview_{plan.task.task_id if plan.task else 'none'}"
        return {
            "packet_revision": self.build_model_packet(plan)["packet_revision"],
            "scope": plan.scope,
            "task_id": task_id,
            "tool": plan.action.tool,
            "args": args,
            "authorization_ref": plan.task_state.get("authorization_ref") if plan.task_state else None,
            "note": "tool receives only fields required for this action",
        }

    # -- explicit side-effect / event helpers --------------------------------

    def append_user_request(self, text: str, *, now: Any = None, scope: str = "personal",
                            actor: str = "user") -> Event:
        return self.store.append("user_message", {"text": text}, scope=scope, actor=actor, ts=now)

    def route_late_receipt(self, operation_id: str, *, now: Any = None,
                           scope: str = "personal") -> Event:
        op = None
        state, _ = restore_state(self.store, now=_as_dt(now), scope=scope,
                                 checkpoint_key=self.checkpoint_key)
        op = state.operations.get(operation_id)
        if op is None or op.receipt_seq is None:
            raise ValueError("no received late receipt for this operation")
        return self.store.append(
            "receipt_routed",
            {"operation_id": operation_id, "task_id": op.task_id, "receipt_id": op.receipt_id},
            scope=scope, ts=now,
        )

    def reconcile_with_tool(self, operation_id: str, tool: Any, *, now: Any = None,
                            scope: str = "personal") -> dict[str, Any]:
        """Query external state for an unknown outcome and record a verified receipt.

        Read-only query; never dispatches or replays the original side effect.
        """
        state, _ = restore_state(self.store, now=_as_dt(now), scope=scope,
                                 checkpoint_key=self.checkpoint_key)
        op = state.operations.get(operation_id)
        if op is None:
            return {"resolved": False, "status": "unknown_operation"}
        if op.receipt_seq is not None:
            return {"resolved": True, "status": "already_receipted", "receipt": op.receipt}
        result = tool.query(op.idempotency_key)
        if result is None:
            return {"resolved": False, "status": "unknown", "operation_id": operation_id}
        receipt_id = f"reconcile_{operation_id}"
        ev = self.store.append(
            "operation_receipt",
            {"operation_id": operation_id, "receipt_id": receipt_id,
             "status": result.get("status", "unknown"),
             "details": result, "task_id": op.task_id},
            scope=scope, ts=now, event_id=f"{operation_id}_reconcile_receipt",
        )
        if result.get("status") in ("succeeded", "confirmed"):
            self.store.append(
                "step_confirmed",
                {"task_id": op.task_id, "step_id": op.step_id, "evidence_ref": ev.event_id,
                 "operation_id": operation_id},
                scope=scope, ts=now,
            )
        return {"resolved": True, "status": result.get("status"), "receipt": result,
                "receipt_event_id": ev.event_id}

    def align_versions(self, task_id: str, source_id: str, version: str,
                       row_map: dict[str, int], *, now: Any = None,
                       scope: str = "personal") -> Event:
        return self.store.append(
            "version_aligned",
            {"task_id": task_id, "source_id": source_id, "version": version, "row_map": row_map},
            scope=scope, ts=now,
        )

    def match_prospective(self, *, now: Any = None, event_type: str | None = None,
                          cues: list[str] | None = None, scope: str = "personal") -> list[dict[str, Any]]:
        state, _ = restore_state(self.store, now=_as_dt(now), scope=scope,
                                 checkpoint_key=self.checkpoint_key)
        return match_intentions(state, now=_as_dt(now), event_type=event_type,
                                cues=cues or [], scope=scope)
