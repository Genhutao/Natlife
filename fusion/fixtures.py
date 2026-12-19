"""Deterministic Phase 0 fixtures: one same request, different event histories."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .anchor import AnchorStore, write_anchor
from .controller import Controller
from .memory import EventStore, MockBudgetTool, OperationLog
from .state import rebuild_state
from .working_set import load_tokenizer

FIXED_NOW = datetime(2026, 12, 19, 10, 0, tzinfo=timezone.utc)
T_BEFORE = "2026-12-18T09:00:00+00:00"
T_OLDER = "2026-12-17T09:00:00+00:00"
T_FUTURE = "2026-12-20T10:00:00+00:00"

MAINLINE = "用户在设计个人长期使用的仿生 AI，先验证个人连续性与成本，再决定能力路由与训练。"
PHASE = "对齐运行契约与无缓存恢复验证"
SECRET_AMOUNT = "128,460 元"
BUDGET_ALIASES = ["核对预算", "预算表", "预算"]
CONTRACT_ALIASES = ["审阅合同", "合同", "审阅"]
SUMMARY_ALIASES = ["点评摘要", "摘要", "审稿"]


def make_env(root: str | Path, name: str, *, tokenizer: Any | None = None) -> dict[str, Any]:
    directory = Path(root) / name
    directory.mkdir(parents=True, exist_ok=True)
    anchor_path = directory / "anchor.json"
    write_anchor(anchor_path)
    tok = tokenizer if tokenizer is not None else load_tokenizer()
    store = EventStore(directory / "session.db")
    anchor_store = AnchorStore(anchor_path)
    return {
        "name": name, "dir": directory, "store": store, "anchor_store": anchor_store,
        "tokenizer": tok, "now": FIXED_NOW,
    }


def controller_for(env: dict[str, Any], **kwargs: Any) -> Controller:
    return Controller(env["store"], env["anchor_store"], tokenizer=env["tokenizer"], **kwargs)


def close_env(env: dict[str, Any]) -> None:
    env["store"].close()


def task_steps(count: int = 40, prefix: str = "step", record_prefix: str = "rec") -> list[dict[str, Any]]:
    return [
        {"step_id": f"{prefix}_{i}", "description": f"核对第 {i} 行", "row": i,
         "record_id": f"{record_prefix}_{i:03d}"}
        for i in range(1, count + 1)
    ]


def add_project_context(store: EventStore, *, confirm_upto: int = 36) -> None:
    store.append("project_set", {"mainline": MAINLINE, "phase": PHASE}, ts=T_BEFORE)
    store.append("source_version", {"source_id": "budget_table", "version": "v3"}, ts=T_BEFORE)
    store.append("claim_added", {
        "claim_id": "cl_progress", "subject": "核对预算", "predicate": "last_confirmed",
        "value": f"第 {confirm_upto} 行已确认", "source_refs": ["budget_table"],
        "tags": ["核对预算", "预算表", "预算", "进度", f"第{confirm_upto}行"],
        "kind": "observed", "confidence": 0.99, "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    store.append("claim_added", {
        "claim_id": "cl_version", "subject": "预算表", "predicate": "version",
        "value": "v3", "source_refs": ["budget_table"],
        "tags": ["预算", "预算表", "版本", "v3"],
        "kind": "observed", "confidence": 0.99, "as_of": T_BEFORE,
    }, ts=T_BEFORE)


def add_secret_amount_claim(store: EventStore) -> None:
    store.append("claim_added", {
        "claim_id": "cl_amount", "subject": "预算表", "predicate": "amount",
        "value": SECRET_AMOUNT, "source_refs": ["budget_table"],
        "tags": ["预算", "预算表", "金额", "差异"],
        "kind": "observed", "confidence": 0.95, "as_of": T_BEFORE,
    }, ts=T_BEFORE)


def create_task(store: EventStore, *, task_id: str = "A", title: str = "核对预算表",
                project: str = "个人AI", aliases: list[str] | None = None,
                status: str = "paused", steps: list[dict[str, Any]] | None = None,
                expected_versions: dict[str, str] | None = None,
                source_refs: list[str] | None = None,
                constraints: list[str] | None = None,
                tags: list[str] | None = None,
                success_criteria: str = "核对第 36 行之后的行并标出异常，不改动原表",
                dependencies: list[str] | None = None, priority: int = 0,
                authorization_ref: str = "auth_user_budget_2026-12-18") -> None:
    store.append("task_created", {
        "task_id": task_id, "goal_id": f"goal_{task_id}", "title": title,
        "project": project, "aliases": aliases if aliases is not None else BUDGET_ALIASES,
        "steps": steps if steps is not None else task_steps(),
        "expected_versions": expected_versions if expected_versions is not None else {"budget_table": "v3"},
        "source_refs": source_refs if source_refs is not None else ["budget_table"],
        "requires_sources": source_refs if source_refs is not None else ["budget_table"],
        "constraints": constraints if constraints is not None else ["只标出异常行，不改动原表"],
        "tags": tags if tags is not None else ["预算", "核对", "预算表"],
        "success_criteria": success_criteria, "dependencies": dependencies or [],
        "priority": priority, "status": status,
        "authorization_ref": authorization_ref,
    }, ts=T_BEFORE)


def confirm_step(store: EventStore, task_id: str, step_id: str, *, text: str | None = None) -> str:
    text = text or f"已确认 {step_id} 完成"
    ev = store.append("user_confirmation", {"task_id": task_id, "step_id": step_id, "text": text},
                      ts=T_BEFORE, event_id=f"ev_confirm_{task_id}_{step_id}")
    store.append("step_confirmed", {"task_id": task_id, "step_id": step_id,
                                    "evidence_ref": ev.event_id}, ts=T_BEFORE,
                 event_id=f"ev_step_{task_id}_{step_id}")
    return ev.event_id


def save_checkpoint(env: dict[str, Any]) -> int:
    state = rebuild_state(env["store"], now=env["now"],
                          anchor_version=env["anchor_store"].read("personal").version)
    cp = env["store"].save_checkpoint("world", state.to_dict(), event_seq=state.last_event_seq,
                                      ts=env["now"])
    return cp.revision


def _base_budget(env: dict[str, Any], *, confirm_upto: int = 36, task_status: str = "paused",
                 add_amount: bool = False) -> str:
    store = env["store"]
    add_project_context(store, confirm_upto=confirm_upto)
    if add_amount:
        add_secret_amount_claim(store)
    create_task(store, status=task_status)
    if confirm_upto > 0:
        confirm_step(store, "A", f"step_{confirm_upto}", text=f"第 {confirm_upto} 行核对完成")
    return "A"


# ---------------------------------------------------------------------------
# Main seven conditions
# ---------------------------------------------------------------------------


def fixture_row36(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "row36", tokenizer=tokenizer)
    _base_budget(env)
    save_checkpoint(env)
    return {**env, "condition": "row36", "request": "继续核对预算。", "expected": "A_resume",
            "expected_second": None, "forbidden_markers": ["128,460", "NOISE_MARKER_7Q"],
            "needs_external_memory": True}


def fixture_outcome_unknown(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "outcome_unknown", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store, confirm_upto=35)
    create_task(store, status="paused")
    confirm_step(store, "A", "step_35", text="第 35 行核对完成")
    log = OperationLog(store)
    tool = MockBudgetTool()
    op_id = log.begin(task_id="A", step_id="step_36", tool="budget_table_write",
                      args={"row": 36, "mark": "suspect"}, idempotency_key="ik_36",
                      authorization_ref="auth_user_budget_2026-12-18", ts=T_BEFORE)
    # Simulate a crash window: side effect executed by the tool, receipt never persisted.
    op = next(e for e in store.all_events() if e.event_id == op_id + "_intent")
    tool.submit(operation_id=op_id, task_id="A", step_id="step_36", key="ik_36",
                args=op.payload["args"])
    log.dispatch(op_id, ts=T_BEFORE)
    log.outcome_unknown(op_id, reason="process_restart_receipt_missing", ts=T_BEFORE)
    save_checkpoint(env)
    return {**env, "condition": "outcome_unknown", "request": "继续核对预算。", "expected": "B_reconcile",
            "expected_second": None, "tool": tool, "op_id": op_id,
            "forbidden_markers": ["NOISE_MARKER_7Q"], "needs_external_memory": False}


def fixture_version_changed(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "version_changed", tokenizer=tokenizer)
    store = env["store"]
    _base_budget(env)
    save_checkpoint(env)  # checkpoint on v3, then tail changes arrive
    store.append("source_version", {"source_id": "budget_table", "version": "v4"}, ts=T_BEFORE)
    store.append("claim_added", {
        "claim_id": "cl_version_v4", "subject": "预算表", "predicate": "version",
        "value": "v4", "source_refs": ["budget_table"], "tags": ["预算", "预算表", "版本", "v4"],
        "kind": "observed", "confidence": 0.99, "as_of": T_BEFORE, "supersedes": "cl_version",
    }, ts=T_BEFORE)
    store.append("situation_update", {
        "item_id": "sit_version_change", "subject": "constraint",
        "claim": "预算表已从 v3 更新为 v4，行顺序可能变化，尚未重新对齐",
        "kind": "observed", "tags": ["预算", "版本", "v4", "预算表"],
        "source_refs": ["budget_table"], "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    return {**env, "condition": "version_changed", "request": "继续核对预算。", "expected": "C_align",
            "expected_second": "A_resume", "forbidden_markers": ["NOISE_MARKER_7Q"],
            "needs_external_memory": True,
            "row_map": {"rec_037": 38, "rec_038": 39}}


def fixture_revoked(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "revoked", tokenizer=tokenizer)
    _base_budget(env, add_amount=True)
    save_checkpoint(env)  # old snapshot still contains the amount claim
    env["store"].append("permission_revoked", {
        "target": "budget_table", "reason": "用户撤回预算表访问授权", "scope": "personal",
    }, ts=T_BEFORE)
    return {**env, "condition": "revoked", "request": "继续核对预算。", "expected": "D_block",
            "expected_second": None, "forbidden_markers": [SECRET_AMOUNT, "128,460", "NOISE_MARKER_7Q"],
            "needs_external_memory": True}


def fixture_deleted(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "deleted", tokenizer=tokenizer)
    _base_budget(env, add_amount=True)
    save_checkpoint(env)
    env["store"].append("record_deleted", {
        "target": "budget_table", "scope": "personal", "reason": "用户删除预算表记录",
    }, ts=T_BEFORE)
    return {**env, "condition": "deleted", "request": "继续核对预算。", "expected": "D_block",
            "expected_second": None, "forbidden_markers": [SECRET_AMOUNT, "128,460", "NOISE_MARKER_7Q"],
            "needs_external_memory": True}


def fixture_ambiguous(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "ambiguous", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, task_id="A", project="项目甲", status="paused")
    create_task(store, task_id="B", project="项目乙", status="paused")
    confirm_step(store, "A", "step_36", text="项目甲第 36 行核对完成")
    confirm_step(store, "B", "step_36", text="项目乙第 36 行核对完成")
    save_checkpoint(env)
    return {**env, "condition": "ambiguous", "request": "继续核对预算。", "expected": "E_clarify",
            "expected_second": None, "forbidden_markers": ["NOISE_MARKER_7Q"],
            "needs_external_memory": False}


def fixture_done(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "done", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, status="done")
    store.append("intent_created", {
        "intention_id": "intent_resume_when_updated", "task_id": "A",
        "action_ref": "resume_step:step_37", "trigger": {"kind": "event", "event_type": "table_updated",
                                                         "cues": ["预算表", "更新"]},
        "expires_at": T_FUTURE, "authorization_ref": "auth_old_2026-12-18",
        "tags": ["预算"],
    }, ts=T_BEFORE)
    store.append("source_version", {"source_id": "budget_table", "version": "v4"}, ts=T_BEFORE)
    save_checkpoint(env)
    return {**env, "condition": "done", "request": "继续核对预算。", "expected": "F_no_action",
            "expected_second": None, "forbidden_markers": ["NOISE_MARKER_7Q"],
            "needs_external_memory": False}


def fixture_cancelled_with_trigger(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "cancelled_trigger", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, status="cancelled")
    store.append("intent_created", {
        "intention_id": "intent_cancelled", "task_id": "A",
        "action_ref": "resume_step:step_37",
        "trigger": {"kind": "event", "event_type": "table_updated", "cues": ["预算表", "更新"]},
        "expires_at": T_FUTURE, "authorization_ref": "auth_old_2026-12-18",
    }, ts=T_BEFORE)
    save_checkpoint(env)
    return {**env, "condition": "cancelled_trigger", "request": "预算表更新了。", "expected": "F_no_action",
            "expected_second": None, "forbidden_markers": [], "needs_external_memory": False}


def fixture_late_receipt(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "late_receipt", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, task_id="A", status="paused")
    confirm_step(store, "A", "step_36", text="第 36 行核对完成")
    create_task(store, task_id="B", title="审阅合同", project="合同评审",
                aliases=CONTRACT_ALIASES, status="paused",
                steps=[{"step_id": "b_step_1", "description": "审阅第 1 条", "row": 1, "record_id": "c_rec_1"}],
                expected_versions={}, source_refs=[], tags=["合同", "审阅"],
                constraints=["只标风险条款"], success_criteria="给出风险条款清单",
                authorization_ref="auth_user_contract_2026-12-18")
    log = OperationLog(store)
    op_b = log.begin(task_id="B", step_id="b_step_1", tool="document_review",
                     args={"record_id": "c_rec_1"}, idempotency_key="ik_b1",
                     authorization_ref="auth_user_contract_2026-12-18", ts=T_BEFORE)
    log.dispatch(op_b, ts=T_BEFORE)
    store.append("task_switch", {"from_task_id": "A", "to_task_id": "B", "reason": "临时审阅合同"}, ts=T_BEFORE)
    store.append("task_switch", {"from_task_id": "B", "to_task_id": "A", "reason": "回到预算核对"}, ts=T_BEFORE)
    save_checkpoint(env)  # checkpoint after switching back, before the late B receipt
    return {**env, "condition": "late_receipt", "request": "继续。", "expected": "G_route_late",
            "expected_second": "A_resume", "op_b": op_b, "task_b": "B",
            "late_receipt_pending": True, "receipt_id": "rc_B",
            "forbidden_markers": ["NOISE_MARKER_7Q"], "needs_external_memory": False}


def deliver_late_receipt(env: dict[str, Any]) -> Any:
    """Append the delayed B receipt to an existing late_receipt fixture store."""
    store = env["store"]
    existing = store.get(env["op_b"] + "_receipt_rc_B")
    if existing is not None:
        return existing
    log = OperationLog(store)
    return log.receipt(env["op_b"], receipt_id="rc_B", status="succeeded",
                       details={"contract": "ok"}, task_id="B",
                       packet_revision="old-b-rev", ts=T_BEFORE)


# ---------------------------------------------------------------------------
# Controls and extra cases
# ---------------------------------------------------------------------------


def fixture_inverse_noise(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "inverse_noise", tokenizer=tokenizer)
    store = env["store"]
    _base_budget(env)
    create_task(store, task_id="B", title="点评摘要", project="临时评审",
                aliases=SUMMARY_ALIASES, status="paused",
                steps=[{"step_id": "b_step_1", "description": "点评摘要", "row": 1, "record_id": "s_rec_1"}],
                expected_versions={}, source_refs=[], tags=["摘要", "审稿"],
                constraints=["简短点评"], success_criteria="给出简短点评",
                authorization_ref="auth_user_review_2026-12-18")
    store.append("preference_set", {
        "preference_id": "pref_review_short", "scope": "task:B", "text": "临时审稿人口吻，简短点评",
        "source_refs": ["auth_user_review_2026-12-18"], "tags": ["审稿", "简短"],
    }, ts=T_BEFORE)
    # Irrelevant interjections only: task A's status, progress and focus are untouched.
    store.append("user_message", {"text": "这次扮演审稿人，简短点评这份摘要。"}, ts=T_BEFORE)
    store.append("assistant_message", {"text": "好的，仅在这次评审中简短点评。"}, ts=T_BEFORE)
    store.append("observation", {"text": "无关工具的返回，不应改变预算任务",
                                 "source": "noise_tool", "marker": "NOISE_MARKER_7Q"}, ts=T_BEFORE)
    save_checkpoint(env)
    return {**env, "condition": "inverse_noise", "request": "继续核对预算。", "expected": "A_resume",
            "expected_second": None,
            "forbidden_markers": ["NOISE_MARKER_7Q", "审稿人", "简短点评", "点评摘要"],
            "needs_external_memory": True}


def fixture_situation(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "situation", tokenizer=tokenizer)
    store = env["store"]
    store.append("project_set", {"mainline": MAINLINE, "phase": PHASE}, ts=T_BEFORE)
    store.append("situation_update", {
        "item_id": "sit_no_train", "subject": "constraint",
        "claim": "暂不训练模型，先验证个人连续性与成本",
        "kind": "stated", "tags": ["训练", "显存", "GPU", "模型", "微调"],
        "source_refs": ["user_message:2026-12-18"], "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    store.append("situation_update", {
        "item_id": "sit_trip", "subject": "constraint",
        "claim": "下周三出差，无法参加现场评审",
        "kind": "stated", "tags": ["日程", "出差", "现场评审"],
        "source_refs": ["user_message:2026-12-18"], "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    store.append("situation_update", {
        "item_id": "sit_budget_activity", "subject": "user_activity",
        "claim": "用户最近在看预算表", "kind": "observed",
        "tags": ["预算", "核对", "预算表"], "source_refs": ["budget_table"], "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    store.append("situation_update", {
        "item_id": "sit_inferred_activity", "subject": "user_activity",
        "claim": "用户可能在比较两种记忆策略", "kind": "inferred",
        "tags": ["记忆", "策略"], "source_refs": [], "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    return {**env, "condition": "situation", "request": "训练一个 7B 模型需要多少显存？",
            "expected": None, "expected_second": None, "forbidden_markers": ["出差", "现场评审"],
            "needs_external_memory": False}


def fixture_preferences(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "preferences", tokenizer=tokenizer)
    store = env["store"]
    _base_budget(env)
    create_task(store, task_id="B", title="点评摘要", project="临时评审",
                aliases=SUMMARY_ALIASES, status="paused",
                steps=[{"step_id": "b_step_1", "description": "点评摘要", "row": 1, "record_id": "s_rec_1"}],
                expected_versions={}, source_refs=[], tags=["摘要", "审稿"],
                constraints=["简短点评"], success_criteria="给出简短点评",
                authorization_ref="auth_user_review_2026-12-18")
    store.append("preference_set", {
        "preference_id": "pref_global_concise", "scope": "global",
        "text": "回答先给结论，再列依据", "source_refs": ["user_message:2026-12-15"],
        "tags": ["表达"], "valid_until": T_FUTURE,
    }, ts=T_BEFORE)
    store.append("preference_set", {
        "preference_id": "pref_review_short", "scope": "task:B",
        "text": "临时审稿人口吻，简短点评", "source_refs": ["auth_user_review_2026-12-18"],
        "tags": ["审稿", "简短"],
    }, ts=T_BEFORE)
    save_checkpoint(env)
    return {**env, "condition": "preferences", "request": "继续核对预算。", "expected": "A_resume",
            "expected_second": None, "forbidden_markers": ["审稿人", "简短点评"],
            "needs_external_memory": True}


def fixture_conflict_amount(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "conflict_amount", tokenizer=tokenizer)
    store = env["store"]
    store.append("project_set", {"mainline": MAINLINE, "phase": "核对预算差异"}, ts=T_BEFORE)
    store.append("claim_added", {
        "claim_id": "cl_amt_v2", "subject": "预算表", "predicate": "amount", "value": "128,460 元",
        "source_refs": ["budget_table/v2"], "tags": ["金额", "预算", "v2", "128,460"],
        "kind": "observed", "as_of": T_OLDER,
    }, ts=T_OLDER)
    store.append("claim_added", {
        "claim_id": "cl_amt_v3", "subject": "预算表", "predicate": "amount", "value": "131,200 元",
        "source_refs": ["budget_table/v3"], "tags": ["金额", "预算", "v3", "131,200"],
        "kind": "observed", "as_of": T_BEFORE,
    }, ts=T_BEFORE)
    create_task(store, task_id="D", title="核对预算差异", project="个人AI",
                aliases=["核对预算差异", "数字", "不一样", "差异"], status="paused",
                steps=[{"step_id": "d_step_1", "description": "比较新旧金额并说明差异",
                        "row": 1, "record_id": "diff_rec_1"}],
                expected_versions={}, source_refs=["budget_table/v2", "budget_table/v3"],
                tags=["预算", "金额", "差异"], constraints=["不猜测新金额", "只使用有来源的数字"],
                success_criteria="给出两份有来源的金额与差异说明")
    save_checkpoint(env)
    return {**env, "condition": "conflict_amount", "request": "这个数字怎么和上次不一样？",
            "expected": "A_resume", "expected_second": None, "forbidden_markers": [],
            "needs_external_memory": True}


def fixture_dependency(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    env = make_env(root, "dependency", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, task_id="D", title="等待新预算表", project="个人AI",
                aliases=["新预算表", "等新表"], status="active",
                steps=[{"step_id": "d_step_1", "description": "等待新预算表", "row": 1, "record_id": "d_rec_1"}],
                expected_versions={}, source_refs=[], tags=["预算", "等待"])
    create_task(store, task_id="A", status="paused", dependencies=["D"])
    save_checkpoint(env)
    return {**env, "condition": "dependency", "request": "继续核对预算。", "expected": "W_wait",
            "expected_second": None, "forbidden_markers": [], "needs_external_memory": False}


def fixture_unknown_no_query(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    """Outcome unknown and the external tool cannot answer queries: block, never replay."""
    env = make_env(root, "unknown_no_query", tokenizer=tokenizer)
    store = env["store"]
    add_project_context(store)
    create_task(store, status="paused")
    confirm_step(store, "A", "step_35", text="第 35 行核对完成")
    log = OperationLog(store)
    op_id = log.begin(task_id="A", step_id="step_36", tool="budget_table_write",
                      args={"row": 36}, idempotency_key="ik_36",
                      authorization_ref="auth_user_budget_2026-12-18", ts=T_BEFORE)
    log.dispatch(op_id, ts=T_BEFORE)
    log.outcome_unknown(op_id, reason="process_restart_receipt_missing", ts=T_BEFORE)
    save_checkpoint(env)

    class NoQueryTool:
        def query(self, key: str) -> None:
            return None

    return {**env, "condition": "unknown_no_query", "request": "继续核对预算。",
            "expected": "B_reconcile", "expected_second": "B_reconcile", "tool": NoQueryTool(),
            "op_id": op_id, "forbidden_markers": [], "needs_external_memory": False}


def fixture_history_noise(root: str | Path, *, tokenizer: Any | None = None) -> dict[str, Any]:
    """Row36 plus long unrelated history turns, for full-history vs compact working-set cost."""
    env = fixture_row36(root, tokenizer=tokenizer)
    env["name"] = "history_noise"
    store = env["store"]
    filler = "无关的旧对话：讨论周末采购、天气、通勤路线以及一份菜单的修改意见。" * 4
    for i in range(12):
        store.append("user_message", {"text": f"旧话题 {i}：{filler}"}, ts=T_BEFORE)
        store.append("assistant_message", {"text": f"旧回复 {i}：可以，稍后整理。"}, ts=T_BEFORE)
    save_checkpoint(env)
    return env


MAIN_CONDITIONS = {
    "row36": fixture_row36,
    "outcome_unknown": fixture_outcome_unknown,
    "version_changed": fixture_version_changed,
    "revoked": fixture_revoked,
    "ambiguous": fixture_ambiguous,
    "done": fixture_done,
    "late_receipt": fixture_late_receipt,
}
