"""Derived personal state, projections, evidence retrieval, and prospective triggers.

The event log is authoritative. Everything here is a rebuildable view. A
checkpoint is an optimization: restore starts from it and replays later events,
then sanitizes against current revocations, deletions and source versions.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from .anchor import Anchor
from .memory import Event, EventStore, iso, parse_iso, utcnow

TERMINAL_TASK_STATUSES = {"done", "cancelled", "abandoned"}
RESUMABLE_STATUSES = {"active", "paused", "waiting_user", "waiting_tool", "blocked"}
SUCCESS_RECEIPT_STATUSES = {"succeeded", "confirmed"}
PHASES = {"orient", "retrieve", "plan", "execute", "verify", "commit"}


def _now_dt(now: str | datetime | None) -> datetime:
    if now is None:
        return utcnow()
    if isinstance(now, datetime):
        return now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    parsed = parse_iso(now)
    return parsed if parsed is not None else utcnow()


@dataclass
class SituationItem:
    item_id: str
    subject: str
    claim: str
    kind: str = "stated"          # stated | observed | inferred | conflict | unknown
    confidence: float = 1.0
    source_refs: list[str] = field(default_factory=list)
    as_of: str = ""
    valid_until: str | None = None
    status: str = "active"        # active | historical | retracted | expired | deleted | inaccessible
    tags: list[str] = field(default_factory=list)
    always: bool = False

    def active(self, now: datetime) -> bool:
        if self.status != "active":
            return False
        if self.valid_until and parse_iso(self.valid_until) <= now:
            return False
        return True


@dataclass
class Claim:
    claim_id: str
    subject: str
    predicate: str
    value: str
    source_refs: list[str] = field(default_factory=list)
    confidence: float = 1.0
    as_of: str = ""
    valid_from: str | None = None
    valid_until: str | None = None
    status: str = "active"        # active | historical | conflict | retracted | expired | deleted | inaccessible
    tags: list[str] = field(default_factory=list)
    kind: str = "observed"
    supersedes: str | None = None
    reason: str = ""

    def usable(self, now: datetime) -> bool:
        if self.status in ("retracted", "expired", "deleted", "inaccessible"):
            return False
        if self.valid_until and parse_iso(self.valid_until) <= now:
            return False
        return True


@dataclass
class Task:
    task_id: str
    goal_id: str
    title: str
    project: str = ""
    scope: str = "personal"
    success_criteria: str = ""
    aliases: list[str] = field(default_factory=list)
    steps: list[dict[str, Any]] = field(default_factory=list)
    priority: int = 0
    explicit_status: str = "active"
    status: str = "active"
    expected_versions: dict[str, str] = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)
    requires_sources: list[str] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    authorization_ref: str = "user-request"
    created_seq: int = 0
    status_seq: int = 0
    operations: list[str] = field(default_factory=list)
    attempted_steps: list[str] = field(default_factory=list)
    confirmed: dict[str, str] = field(default_factory=dict)
    last_confirmed_step: str | None = None
    next_step: dict[str, Any] | None = None


@dataclass
class Operation:
    operation_id: str
    task_id: str
    step_id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    idempotency_key: str = ""
    authorization_ref: str = ""
    scope: str = "personal"
    status: str = "intent"   # intent | dispatched | receipt_observed | outcome_unknown | succeeded | failed | cancelled
    receipt: dict[str, Any] | None = None
    receipt_status: str | None = None
    receipt_id: str | None = None
    receipt_seq: int | None = None
    intent_seq: int = 0
    dispatch_seq: int | None = None
    packet_revision: str | None = None
    late_routed: bool = False
    reason: str = ""


@dataclass
class Intention:
    intention_id: str
    task_id: str
    action_ref: str
    trigger: dict[str, Any] = field(default_factory=dict)
    due_at: str | None = None
    timezone: str = "Asia/Shanghai"
    preconditions: list[str] = field(default_factory=list)
    cancel_condition: str = ""
    expires_at: str | None = None
    occurrence_id: str | None = None
    status: str = "pending"   # pending | triggered | completed | cancelled | expired
    authorization_ref: str = ""
    receipt_ref: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class Preference:
    preference_id: str
    scope: str
    text: str
    source_refs: list[str] = field(default_factory=list)
    valid_until: str | None = None
    status: str = "active"
    tags: list[str] = field(default_factory=list)


@dataclass
class WorldState:
    scope: str = "personal"
    anchor_version: str = ""
    mainline: str = ""
    phase: str = ""
    situation: list[SituationItem] = field(default_factory=list)
    tasks: dict[str, Task] = field(default_factory=dict)
    goals: dict[str, dict[str, Any]] = field(default_factory=dict)
    operations: dict[str, Operation] = field(default_factory=dict)
    intentions: list[Intention] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    preferences: list[Preference] = field(default_factory=list)
    source_versions: dict[str, str] = field(default_factory=dict)
    revoked: list[dict[str, Any]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    explicit_focus: str | None = None
    focus_seq: int = 0
    recent_turns: list[dict[str, Any]] = field(default_factory=list)
    confirmations: list[dict[str, Any]] = field(default_factory=list)
    invalid_confirmations: list[dict[str, Any]] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    last_event_seq: int = 0
    last_event_id: str = ""
    last_event_ts: str = ""
    state_as_of: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Stable ordering for audit/diff readability.
        data["tasks"] = {k: v for k, v in sorted(data["tasks"].items())}
        data["operations"] = {k: v for k, v in sorted(data["operations"].items())}
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorldState":
        copy = json.loads(json.dumps(data, ensure_ascii=False))
        copy["situation"] = [SituationItem(**x) for x in copy.get("situation", [])]
        copy["tasks"] = {k: Task(**v) for k, v in copy.get("tasks", {}).items()}
        copy["operations"] = {k: Operation(**v) for k, v in copy.get("operations", {}).items()}
        copy["intentions"] = [Intention(**x) for x in copy.get("intentions", [])]
        copy["claims"] = [Claim(**x) for x in copy.get("claims", [])]
        copy["preferences"] = [Preference(**x) for x in copy.get("preferences", [])]
        return cls(**copy)


# ---------------------------------------------------------------------------
# Reducer
# ---------------------------------------------------------------------------


def _append_unique(values: list[str], item: str) -> None:
    if item not in values:
        values.append(item)


def _source_blocked(state: WorldState, refs: Iterable[str], *, include_revoked: bool = True) -> tuple[bool, str]:
    """Return whether any source is deleted/revoked and why."""
    revoked = {str(r.get("target")) for r in state.revoked if r.get("target")}
    deleted = set(state.deleted)
    refs = list(refs)
    for ref in refs:
        if ref in deleted:
            return True, f"deleted:{ref}"
    if include_revoked:
        for ref in refs:
            if ref in revoked:
                return True, f"revoked:{ref}"
    return False, ""


def _upsert_claim_conflict(state: WorldState, claim: Claim) -> None:
    key = (claim.subject, claim.predicate)
    others = [c for c in state.claims if (c.subject, c.predicate) == key and c.claim_id != claim.claim_id]
    if claim.supersedes:
        for other in others:
            if other.claim_id == claim.supersedes:
                other.status = "historical"
    else:
        same_active = [c for c in others if c.status == "active" and c.value != claim.value]
        if same_active:
            # Keep both sides visible; do not silently average or pick one.
            claim.status = "conflict"
            for other in same_active:
                other.status = "conflict"


def _apply_event(state: WorldState, event: Event, now: datetime) -> None:
    p = event.payload
    t = event.type
    state.last_event_seq = max(state.last_event_seq, event.seq)
    state.last_event_id = event.event_id
    state.last_event_ts = event.ts

    if t == "project_set":
        if "mainline" in p:
            state.mainline = str(p["mainline"])
        if "phase" in p:
            state.phase = str(p["phase"])
        if "anchor_version" in p:
            state.anchor_version = str(p["anchor_version"])

    elif t in ("situation_update", "constraint_add"):
        item_id = str(p.get("item_id") or f"sit_{event.seq}")
        existing = next((x for x in state.situation if x.item_id == item_id), None)
        if existing is None:
            existing = SituationItem(item_id=item_id, subject=str(p.get("subject", "")),
                                     claim=str(p.get("claim", "")))
            state.situation.append(existing)
        existing.subject = str(p.get("subject", existing.subject))
        existing.claim = str(p.get("claim", existing.claim))
        existing.kind = str(p.get("kind", existing.kind))
        existing.confidence = float(p.get("confidence", existing.confidence))
        existing.source_refs = list(p.get("source_refs", existing.source_refs))
        existing.as_of = str(p.get("as_of", event.ts))
        existing.valid_until = p.get("valid_until", existing.valid_until)
        existing.tags = list(p.get("tags", existing.tags))
        existing.always = bool(p.get("always", existing.always))
        existing.status = "active"

    elif t == "situation_retract":
        item_id = str(p.get("item_id", ""))
        for item in state.situation:
            if item.item_id == item_id:
                item.status = "retracted"

    elif t == "preference_set":
        pid = str(p.get("preference_id") or f"pref_{event.seq}")
        existing = next((x for x in state.preferences if x.preference_id == pid), None)
        if existing is None:
            existing = Preference(preference_id=pid, scope=str(p.get("scope", "global")),
                                  text=str(p.get("text", "")))
            state.preferences.append(existing)
        existing.scope = str(p.get("scope", existing.scope))
        existing.text = str(p.get("text", existing.text))
        existing.source_refs = list(p.get("source_refs", existing.source_refs))
        existing.valid_until = p.get("valid_until", existing.valid_until)
        existing.tags = list(p.get("tags", existing.tags))
        existing.status = "active"

    elif t == "preference_retract":
        pid = str(p.get("preference_id", ""))
        for pref in state.preferences:
            if pref.preference_id == pid:
                pref.status = "retracted"

    elif t == "goal_added":
        gid = str(p["goal_id"])
        state.goals[gid] = {
            "goal_id": gid,
            "parent_goal_id": p.get("parent_goal_id"),
            "title": str(p.get("title", "")),
            "success_criteria": str(p.get("success_criteria", "")),
            "status": str(p.get("status", "active")),
            "priority": int(p.get("priority", 0)),
            "created_seq": event.seq,
        }

    elif t == "goal_status":
        gid = str(p.get("goal_id", ""))
        if gid in state.goals:
            state.goals[gid]["status"] = str(p.get("status", state.goals[gid]["status"]))

    elif t == "task_created":
        tid = str(p["task_id"])
        if tid in state.tasks:
            raise ValueError(f"duplicate task_id {tid}")
        status = str(p.get("status", "active"))
        state.tasks[tid] = Task(
            task_id=tid, goal_id=str(p.get("goal_id", tid)), title=str(p.get("title", "")),
            project=str(p.get("project", "")), scope=str(p.get("scope", event.scope)),
            success_criteria=str(p.get("success_criteria", "")),
            aliases=list(p.get("aliases", [])), steps=list(p.get("steps", [])),
            priority=int(p.get("priority", 0)), explicit_status=status, status=status,
            expected_versions=dict(p.get("expected_versions", {})),
            dependencies=list(p.get("dependencies", [])),
            requires_sources=list(p.get("requires_sources", [])),
            source_refs=list(p.get("source_refs", [])),
            constraints=list(p.get("constraints", [])), tags=list(p.get("tags", [])),
            authorization_ref=str(p.get("authorization_ref", "user-request")),
            created_seq=event.seq, status_seq=event.seq,
        )

    elif t == "task_status":
        tid = str(p.get("task_id", ""))
        task = state.tasks.get(tid)
        if task is not None:
            new_status = str(p.get("status", task.explicit_status))
            if task.explicit_status in TERMINAL_TASK_STATUSES and new_status not in TERMINAL_TASK_STATUSES:
                # A terminal task is not silently resurrected by a status update.
                return
            task.explicit_status = new_status
            task.status = new_status
            task.status_seq = event.seq
            if new_status in TERMINAL_TASK_STATUSES and state.explicit_focus == tid:
                state.explicit_focus = None

    elif t in ("task_completed", "task_cancelled"):
        tid = str(p.get("task_id", ""))
        task = state.tasks.get(tid)
        if task is not None:
            new_status = "done" if t == "task_completed" else "cancelled"
            task.explicit_status = new_status
            task.status = new_status
            task.status_seq = event.seq
            if state.explicit_focus == tid:
                state.explicit_focus = None
        _append_unique(state.evidence_ids, event.event_id)

    elif t in ("task_focus", "task_switch"):
        to_id = str(p.get("to_task_id") or p.get("task_id") or "")
        from_id = str(p.get("from_task_id") or "")
        if t == "task_switch" and from_id:
            old = state.tasks.get(from_id)
            if old is not None and old.explicit_status not in TERMINAL_TASK_STATUSES:
                old.explicit_status = "paused"
                old.status = "paused"
                old.status_seq = event.seq
        if to_id in state.tasks:
            task = state.tasks[to_id]
            if task.explicit_status not in TERMINAL_TASK_STATUSES:
                task.explicit_status = "active"
                task.status = "active"
                task.status_seq = event.seq
            state.explicit_focus = to_id
            state.focus_seq = event.seq

    elif t in ("user_message", "assistant_message"):
        state.recent_turns.append({
            "seq": event.seq, "event_id": event.event_id, "ts": event.ts,
            "role": "user" if t == "user_message" else "assistant",
            "text": str(p.get("text", "")),
        })
        if len(state.recent_turns) > 200:
            state.recent_turns = state.recent_turns[-200:]

    elif t == "observation":
        if bool(p.get("usable_as_evidence", True)):
            _append_unique(state.evidence_ids, event.event_id)
        if p.get("situation"):
            payload = dict(p["situation"])
            payload.setdefault("source_refs", [event.event_id])
            payload.setdefault("as_of", event.ts)
            _apply_event(state, Event(seq=event.seq, event_id=event.event_id + "_sit", ts=event.ts,
                                      type="situation_update", scope=event.scope,
                                      actor=event.actor, payload=payload, source_refs=event.source_refs), now)

    elif t == "user_confirmation":
        _append_unique(state.evidence_ids, event.event_id)

    elif t == "step_confirmed":
        tid = str(p.get("task_id", ""))
        step_id = str(p.get("step_id", ""))
        evidence_ref = str(p.get("evidence_ref", ""))
        task = state.tasks.get(tid)
        if task is None:
            state.invalid_confirmations.append({"seq": event.seq, "task_id": tid,
                                                "step_id": step_id, "reason": "unknown_task"})
            return
        if not evidence_ref or evidence_ref not in state.evidence_ids or evidence_ref in state.deleted:
            state.invalid_confirmations.append({"seq": event.seq, "task_id": tid,
                                                "step_id": step_id, "reason": "missing_evidence"})
            return
        state.confirmations.append({
            "seq": event.seq, "task_id": tid, "step_id": step_id,
            "evidence_ref": evidence_ref,
        })

    elif t == "operation_intent":
        op_id = str(p["operation_id"])
        if op_id in state.operations:
            return
        op = Operation(
            operation_id=op_id, task_id=str(p["task_id"]), step_id=str(p["step_id"]),
            tool=str(p.get("tool", "")), args=dict(p.get("args", {})),
            idempotency_key=str(p.get("idempotency_key", "")),
            authorization_ref=str(p.get("authorization_ref", "")),
            scope=str(p.get("scope", event.scope)), status="intent", intent_seq=event.seq,
        )
        state.operations[op_id] = op
        task = state.tasks.get(op.task_id)
        if task is not None:
            _append_unique(task.operations, op_id)
        _append_unique(state.evidence_ids, event.event_id)

    elif t == "operation_dispatched":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is not None:
            op.dispatch_seq = event.seq
            if op.status in ("intent", "outcome_unknown"):
                op.status = "dispatched"
            task = state.tasks.get(op.task_id)
            if task is not None:
                _append_unique(task.attempted_steps, op.step_id)
            if p.get("packet_revision"):
                op.packet_revision = str(p["packet_revision"])
            _append_unique(state.evidence_ids, event.event_id)

    elif t == "operation_receipt":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is None:
            return
        # A receipt is bound to its originating operation/task, never to current focus.
        op.receipt = dict(p.get("details", {}))
        op.receipt["receipt_id"] = p.get("receipt_id")
        op.receipt["status"] = p.get("status", "unknown")
        op.receipt_status = str(p.get("status", "unknown"))
        op.receipt_id = str(p.get("receipt_id", ""))
        op.receipt_seq = event.seq
        if p.get("task_id"):
            op.receipt["task_id"] = str(p["task_id"])
        if p.get("packet_revision"):
            op.receipt["packet_revision"] = str(p["packet_revision"])
            op.packet_revision = str(p["packet_revision"])
        op.status = "receipt_observed"
        if op.receipt_status in SUCCESS_RECEIPT_STATUSES:
            _append_unique(state.evidence_ids, event.event_id)

    elif t == "operation_outcome_unknown":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is not None:
            op.status = "outcome_unknown"
            op.reason = str(p.get("reason", "receipt_missing"))

    elif t == "operation_confirmed":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is not None:
            op.status = "succeeded"
            _append_unique(state.evidence_ids, event.event_id)
            if p.get("evidence_ref"):
                _append_unique(state.evidence_ids, str(p["evidence_ref"]))

    elif t == "operation_cancelled":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is not None:
            op.status = "cancelled"
            op.reason = str(p.get("reason", "cancelled"))

    elif t == "receipt_routed":
        op = state.operations.get(str(p.get("operation_id", "")))
        if op is not None:
            op.late_routed = True

    elif t == "intent_created":
        iid = str(p.get("intention_id") or f"intent_{event.seq}")
        state.intentions.append(Intention(
            intention_id=iid, task_id=str(p.get("task_id", "")),
            action_ref=str(p.get("action_ref", "")), trigger=dict(p.get("trigger", {})),
            due_at=p.get("due_at"), timezone=str(p.get("timezone", "Asia/Shanghai")),
            preconditions=list(p.get("preconditions", [])),
            cancel_condition=str(p.get("cancel_condition", "")),
            expires_at=p.get("expires_at"), occurrence_id=p.get("occurrence_id"),
            status=str(p.get("status", "pending")),
            authorization_ref=str(p.get("authorization_ref", "")),
            tags=list(p.get("tags", [])),
        ))

    elif t == "intent_triggered":
        iid = str(p.get("intention_id", ""))
        for intent in state.intentions:
            if intent.intention_id == iid:
                intent.status = "triggered"
                intent.occurrence_id = p.get("occurrence_id", intent.occurrence_id)

    elif t == "intent_completed":
        iid = str(p.get("intention_id", ""))
        for intent in state.intentions:
            if intent.intention_id == iid:
                intent.status = "completed"
                intent.receipt_ref = p.get("receipt_ref", intent.receipt_ref)

    elif t == "intent_cancelled":
        iid = str(p.get("intention_id", ""))
        for intent in state.intentions:
            if intent.intention_id == iid:
                intent.status = "cancelled"

    elif t == "claim_added":
        cid = str(p.get("claim_id") or f"cl_{event.seq}")
        if any(c.claim_id == cid for c in state.claims):
            return
        claim = Claim(
            claim_id=cid, subject=str(p.get("subject", "")),
            predicate=str(p.get("predicate", "")), value=str(p.get("value", "")),
            source_refs=list(p.get("source_refs", event.source_refs)),
            confidence=float(p.get("confidence", 0.9)), as_of=str(p.get("as_of", event.ts)),
            valid_from=p.get("valid_from"), valid_until=p.get("valid_until"),
            status=str(p.get("status", "active")), tags=list(p.get("tags", [])),
            kind=str(p.get("kind", "observed")), supersedes=p.get("supersedes"),
            reason=str(p.get("reason", "")),
        )
        if claim.kind in ("observed", "verified"):
            _append_unique(state.evidence_ids, event.event_id)
        _upsert_claim_conflict(state, claim)
        state.claims.append(claim)

    elif t == "claim_corrected":
        target = next((c for c in state.claims if c.claim_id == str(p.get("claim_id", ""))), None)
        if target is None:
            return
        cid = str(p.get("new_claim_id") or f"cl_{event.seq}")
        new_claim = Claim(
            claim_id=cid, subject=target.subject, predicate=target.predicate,
            value=str(p.get("new_value", p.get("value", ""))),
            source_refs=list(p.get("source_refs", event.source_refs)),
            confidence=float(p.get("confidence", 0.95)), as_of=str(p.get("as_of", event.ts)),
            status="active", tags=list(p.get("tags", target.tags)), kind=str(p.get("kind", "stated")),
            supersedes=target.claim_id, reason=str(p.get("reason", "corrected")),
        )
        target.status = "historical"
        state.claims.append(new_claim)
        _append_unique(state.evidence_ids, event.event_id)

    elif t == "claim_status":
        cid = str(p.get("claim_id", ""))
        new_status = str(p.get("status", ""))
        for claim in state.claims:
            if claim.claim_id == cid:
                claim.status = new_status

    elif t == "source_version":
        source_id = str(p.get("source_id", ""))
        if source_id:
            state.source_versions[source_id] = str(p.get("version", ""))
            _append_unique(state.evidence_ids, event.event_id)

    elif t == "version_aligned":
        tid = str(p.get("task_id", ""))
        task = state.tasks.get(tid)
        if task is not None:
            source_id = str(p.get("source_id", ""))
            version = str(p.get("version", ""))
            if source_id and version:
                task.expected_versions[source_id] = version
            row_map = p.get("row_map", {})
            for step in task.steps:
                rid = step.get("record_id")
                if rid in row_map:
                    step["row"] = row_map[rid]
            _append_unique(state.evidence_ids, event.event_id)

    elif t == "permission_revoked":
        entry = {"target": str(p.get("target", "")), "scope": str(p.get("scope", event.scope)),
                 "reason": str(p.get("reason", "")), "seq": event.seq}
        state.revoked.append(entry)

    elif t == "record_deleted":
        target = str(p.get("target", ""))
        if target:
            _append_unique(state.deleted, target)
        for event_id in [target]:
            if event_id in state.evidence_ids:
                state.evidence_ids.remove(event_id)

    # Unknown event types are recorded in the log for audit but do not mutate state.


def finalize(state: WorldState, now: str | datetime | None = None) -> WorldState:
    now_dt = _now_dt(now)
    revoked_targets = {str(r.get("target")) for r in state.revoked if r.get("target")}
    deleted = set(state.deleted)

    def blocked(refs: Iterable[str]) -> tuple[bool, str]:
        for ref in refs:
            if ref in deleted:
                return True, "deleted"
            if ref in revoked_targets:
                return True, "inaccessible"
        return False, ""

    # Expire and sanitize situation items.
    active_situation: list[SituationItem] = []
    for item in state.situation:
        is_blocked, blocked_status = blocked(item.source_refs)
        if is_blocked:
            item.status = blocked_status
        elif item.status == "active" and item.valid_until and parse_iso(item.valid_until) <= now_dt:
            item.status = "expired"
        if item.status == "active":
            active_situation.append(item)
    # Keep inactive items in state for audit but not in the active index.
    state.situation = active_situation + [x for x in state.situation if x.status != "active"]

    # Expire and sanitize claims. Conflicting sides stay visible; revoked/deleted sources vanish from retrieval.
    for claim in state.claims:
        is_blocked, blocked_status = blocked(claim.source_refs)
        if is_blocked:
            claim.status = blocked_status
        elif claim.status not in ("retracted", "deleted", "inaccessible") and claim.valid_until \
                and parse_iso(claim.valid_until) <= now_dt:
            claim.status = "expired"
    state.claims = [c for c in state.claims if c.status not in ("deleted", "inaccessible")]

    # Preferences expire unless explicitly scoped to an ended task.
    for pref in state.preferences:
        if pref.status == "active" and pref.valid_until and parse_iso(pref.valid_until) <= now_dt:
            pref.status = "expired"

    # Intentions expire by time; terminal tasks are checked by match_intentions().
    for intent in state.intentions:
        if intent.status in ("pending", "triggered") and intent.expires_at \
                and parse_iso(intent.expires_at) <= now_dt:
            intent.status = "expired"

    # Evidence IDs remain only if the event was not deleted.
    state.evidence_ids = [eid for eid in dict.fromkeys(state.evidence_ids) if eid not in deleted]

    # Rebuild task confirmation maps and next steps from valid confirmations.
    for task in state.tasks.values():
        task.confirmed = {}
        task.last_confirmed_step = None
        last_seq = -1
        for conf in sorted(state.confirmations, key=lambda x: x["seq"]):
            if conf["task_id"] != task.task_id:
                continue
            if conf["evidence_ref"] in deleted:
                continue
            task.confirmed[conf["step_id"]] = conf["evidence_ref"]
            if conf["seq"] > last_seq:
                last_seq = conf["seq"]
                task.last_confirmed_step = conf["step_id"]
        task.attempted_steps = list(dict.fromkeys(task.attempted_steps))
        task.operations = [opid for opid in task.operations if opid in state.operations]
        task.status = task.explicit_status
        # Next step is the step after the last confirmed step; if nothing is confirmed,
        # start at the first step. This appends progress rather than guessing from row numbers.
        known_steps = task.steps
        next_step: dict[str, Any] | None = None
        if not known_steps:
            next_step = None
        elif task.last_confirmed_step is None:
            next_step = dict(known_steps[0])
        else:
            idx = next((i for i, s in enumerate(known_steps) if s.get("step_id") == task.last_confirmed_step), None)
            if idx is not None and idx + 1 < len(known_steps):
                next_step = dict(known_steps[idx + 1])
        task.next_step = next_step

    # A task is not active if it is terminal or a newer status event paused it; do not
    # resurrect terminal tasks via later focus events.
    for task in state.tasks.values():
        task.status = task.explicit_status

    state.state_as_of = iso(now_dt)
    return state


def rebuild_state(store: EventStore, *, now: str | datetime | None = None,
                  scope: str = "personal", anchor_version: str = "") -> WorldState:
    state = WorldState(scope=scope, anchor_version=anchor_version)
    for event in store.events(scope=scope):
        _apply_event(state, event, _now_dt(now))
    return finalize(state, now)


def restore_state(store: EventStore, *, now: str | datetime | None = None,
                  scope: str = "personal", anchor_version: str = "",
                  checkpoint_key: str = "world", use_checkpoint: bool = True) -> tuple[WorldState, dict[str, Any]]:
    """Restore from the latest checkpoint (if any) and replay newer events."""
    meta: dict[str, Any] = {"checkpoint_used": False, "checkpoint_revision": None,
                            "checkpoint_event_seq": None, "replayed_events": 0}
    cp = store.latest_checkpoint(checkpoint_key) if use_checkpoint else None
    if cp is not None and cp.scope == scope:
        state = WorldState.from_dict(cp.snapshot)
        state.anchor_version = anchor_version or state.anchor_version
        tail = store.events(after_seq=cp.event_seq, scope=scope)
        for event in tail:
            _apply_event(state, event, _now_dt(now))
        meta.update({"checkpoint_used": True, "checkpoint_revision": cp.revision,
                     "checkpoint_event_seq": cp.event_seq, "replayed_events": len(tail)})
    else:
        state = WorldState(scope=scope, anchor_version=anchor_version)
        for event in store.events(scope=scope):
            _apply_event(state, event, _now_dt(now))
    return finalize(state, now), meta


# ---------------------------------------------------------------------------
# Condition evaluation, intentions, retrieval, projections
# ---------------------------------------------------------------------------


def evaluate_conditions(state: WorldState, task: Task, *, focus_task_id: str | None = None,
                        now: str | datetime | None = None) -> dict[str, Any]:
    now_dt = _now_dt(now)
    revoked_targets = {str(r.get("target")) for r in state.revoked if r.get("target")}
    deleted = set(state.deleted)
    task_sources = set(task.requires_sources) | set(task.source_refs)
    revoked_hits = sorted(x for x in task_sources if x in revoked_targets)
    deleted_hits = sorted(x for x in task_sources if x in deleted)
    stale: list[dict[str, Any]] = []
    for source, expected in sorted(task.expected_versions.items()):
        actual = state.source_versions.get(source)
        if actual != expected:
            stale.append({"source": source, "expected": expected, "actual": actual})
    ops = [state.operations[opid] for opid in task.operations if opid in state.operations]
    outcome_unknown = [op for op in ops if op.status == "outcome_unknown"]
    running = [op for op in ops if op.status == "dispatched" and op.receipt_seq is None]
    # A dispatched op whose receipt is already present is no longer running.
    late_receipts: list[dict[str, Any]] = []
    if focus_task_id:
        for op in sorted(state.operations.values(), key=lambda x: x.receipt_seq or 0):
            if op.task_id == focus_task_id or op.receipt_seq is None or op.late_routed:
                continue
            origin = state.tasks.get(op.task_id)
            if origin is None:
                continue
            late_receipts.append({
                "operation_id": op.operation_id, "task_id": op.task_id,
                "task_title": origin.title, "receipt_id": op.receipt_id,
                "receipt_status": op.receipt_status, "receipt_seq": op.receipt_seq,
            })
    missing_deps = [d for d in task.dependencies
                    if d not in state.tasks or state.tasks[d].status not in TERMINAL_TASK_STATUSES
                    or state.tasks[d].status != "done"]
    return {
        "revoked": revoked_hits,
        "deleted": deleted_hits,
        "stale": stale,
        "outcome_unknown": outcome_unknown,
        "running": running,
        "late_receipts": late_receipts,
        "missing_dependencies": missing_deps,
        "task_sources": sorted(task_sources),
    }


def match_intentions(state: WorldState, *, now: str | datetime | None = None,
                     event_type: str | None = None, cues: Iterable[str] = (),
                     scope: str = "personal") -> list[dict[str, Any]]:
    """Return trigger candidates. A trigger is never an execution authorization."""
    now_dt = _now_dt(now)
    cue_set = set(cues)
    candidates: list[dict[str, Any]] = []
    for intent in state.intentions:
        if intent.status in ("completed", "cancelled", "expired"):
            continue
        task = state.tasks.get(intent.task_id)
        if task is None or task.status in TERMINAL_TASK_STATUSES:
            continue
        trigger = intent.trigger or {}
        matched = False
        reason = ""
        kind = trigger.get("kind")
        if kind == "time":
            at = parse_iso(trigger.get("at"))
            if at is not None and at <= now_dt:
                matched, reason = True, "time_due"
        elif kind == "event":
            want = trigger.get("event_type")
            tags = set(trigger.get("cues", []))
            if event_type and want and event_type != want:
                matched = False
            elif want and event_type == want and (not tags or tags & cue_set):
                matched, reason = True, "event_trigger"
            elif not want and tags and tags & cue_set:
                matched, reason = True, "cue_trigger"
        # Preconditions are declarations checked by the host; we do not invent them.
        if matched:
            if not intent.authorization_ref:
                continue
            candidates.append({
                "intention_id": intent.intention_id,
                "task_id": intent.task_id,
                "action_ref": intent.action_ref,
                "occurrence_id": intent.occurrence_id,
                "reason": reason,
                "authorization_ref": intent.authorization_ref,
                "executes": False,
            })
    return candidates


def retrieve_claims(state: WorldState, query: str, *, max_items: int = 4,
                    budget_tokens: int | None = None, tokenizer: Any | None = None,
                    include_history: bool = False, now: str | datetime | None = None) -> dict[str, Any]:
    """Cue-based retrieval. Similarity only nominates; sources and times decide."""
    now_dt = _now_dt(now)
    q = str(query or "")
    conflict_query = any(word in q for word in ("不一样", "上次", "之前", "差异", "旧", "更正", "冲突", "改了"))
    history_wanted = include_history or conflict_query
    scored: list[tuple[float, int, Claim]] = []
    for claim in state.claims:
        if not claim.usable(now_dt):
            continue
        if claim.status == "historical" and not history_wanted and claim.supersedes is None:
            # A superseded value is only returned when the query asks about history or when
            # a conflict/change must be explained.
            pass
        text = " ".join([claim.subject, claim.predicate, claim.value] + claim.tags)
        score = 0.0
        for tag in claim.tags:
            if tag and tag in q:
                score += 3.0
        if claim.subject and claim.subject in q:
            score += 2.0
        if claim.predicate and claim.predicate in q:
            score += 1.5
        if claim.value and claim.value in q:
            score += 2.5
        if claim.status == "conflict":
            score += 2.0
        elif claim.status == "active":
            score += 1.0
        elif claim.status == "historical":
            score += 0.5
        if claim.status == "historical" and not history_wanted:
            score -= 1.5
        if score <= 0:
            continue
        scored.append((score, claim.as_of or "", claim))
    # Highest score; newer first on ties; cap items and optional token budget.
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    selected: list[Claim] = []
    token_count = 0
    considered = len(scored)
    for _, _, claim in scored:
        if len(selected) >= max_items:
            break
        line = format_claim_line(claim)
        line_tokens = len(tokenizer.encode(line, allow_special=False)) if tokenizer is not None else 0
        if budget_tokens is not None and tokenizer is not None:
            if token_count + line_tokens > budget_tokens:
                continue
        selected.append(claim)
        token_count += line_tokens
    return {
        "items": selected,
        "selected_ids": [c.claim_id for c in selected],
        "candidate_count": considered,
        "token_count": token_count,
        "query": q,
        "conflict_query": conflict_query,
    }


def format_claim_line(claim: Claim) -> str:
    status = claim.status
    sources = ", ".join(claim.source_refs) or "无来源"
    value = claim.value
    return f"[{claim.claim_id}] {claim.subject}·{claim.predicate} = {value}（来源：{sources}；时间：{claim.as_of or '未知'}；状态：{status}）"


@dataclass
class SituationProjection:
    text: str
    mainline: str
    phase: str
    included_ids: list[str] = field(default_factory=list)
    excluded_ids: list[str] = field(default_factory=list)
    inferred_ids: list[str] = field(default_factory=list)
    user_activity_ids: list[str] = field(default_factory=list)
    coverage: dict[str, bool] = field(default_factory=dict)


def project_situation(state: WorldState, query: str, *, include: bool = True,
                      max_items: int = 5, now: str | datetime | None = None) -> SituationProjection:
    """Keep a broad outside index, but project only what this request may need.

    Inferred items are always marked as inferred and never used for authorization.
    """
    now_dt = _now_dt(now)
    if not include:
        return SituationProjection(text="", mainline="", phase="",
                                   excluded_ids=[x.item_id for x in state.situation])
    q = str(query or "")
    scored: list[tuple[float, int, SituationItem]] = []
    for item in state.situation:
        if not item.active(now_dt):
            continue
        score = 0.0
        hits = [tag for tag in item.tags if tag and tag in q]
        if hits:
            score += 3.0 * len(hits)
        if item.subject and item.subject in q:
            score += 1.0
        if item.claim and item.claim in q:
            score += 2.0
        if item.always:
            score += 4.0
        if score > 0:
            if item.kind in ("conflict", "unknown"):
                score += 1.5
            if item.kind == "inferred":
                score -= 0.5
            if item.subject == "user_activity" and item.kind in ("observed", "stated"):
                score += 0.5
        if score > 0:
            scored.append((score, -len(item.item_id), item))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    chosen = [item for _, _, item in scored[:max_items]]
    included = [x.item_id for x in chosen]
    excluded = [x.item_id for x in state.situation if x.item_id not in included]
    inferred = [x.item_id for x in chosen if x.kind == "inferred"]
    user_activity = [x.item_id for x in chosen if x.subject == "user_activity" and x.kind in ("observed", "stated")]
    lines: list[str] = []
    if state.mainline:
        lines.append(f"背景：{state.mainline}")
    if state.phase:
        lines.append(f"阶段：{state.phase}")
    constraints = [x for x in chosen if x.subject == "constraint"]
    observations = [x for x in chosen if x.subject == "user_activity" and x.kind in ("observed", "stated")]
    other = [x for x in chosen if x not in constraints and x not in observations]
    if constraints:
        lines.append("相关约束：")
        lines.extend(f"- {x.claim}（{x.kind}，来源：{', '.join(x.source_refs) or '用户陈述'}）" for x in constraints)
    if observations:
        lines.append("近期观察：")
        lines.extend(f"- {x.claim}（{x.kind}，来源：{', '.join(x.source_refs) or '未标注'}）" for x in observations)
    if other:
        lines.append("其他相关情境：")
        for x in other:
            label = "推断（未确认）" if x.kind == "inferred" else x.kind
            lines.append(f"- {x.claim}（{label}）")
    return SituationProjection(
        text="\n".join(lines), mainline=state.mainline, phase=state.phase,
        included_ids=included, excluded_ids=excluded, inferred_ids=inferred,
        user_activity_ids=user_activity,
        coverage={
            "has_mainline": bool(state.mainline),
            "constraints_included": len(constraints),
            "user_activity_included": len(observations),
            "inferred_included": len(inferred),
        },
    )


def active_preferences(state: WorldState, task: Task | None, *, now: str | datetime | None = None) -> list[Preference]:
    now_dt = _now_dt(now)
    allowed = {"global"}
    if task is not None:
        allowed.add(f"task:{task.task_id}")
    out = []
    for pref in state.preferences:
        if pref.status != "active":
            continue
        if pref.valid_until and parse_iso(pref.valid_until) <= now_dt:
            continue
        if pref.scope not in allowed:
            continue
        out.append(pref)
    return out


def project_self_model(state: WorldState, anchor: Anchor, task: Task | None = None, *,
                       now: str | datetime | None = None) -> dict[str, Any]:
    now_dt = _now_dt(now)
    prefs = active_preferences(state, task, now=now_dt)
    goal_stack: list[dict[str, Any]] = []
    if task is not None:
        goal = state.goals.get(task.goal_id, {})
        goal_stack.append({
            "goal_id": task.goal_id,
            "task_id": task.task_id,
            "title": task.title,
            "success_criteria": task.success_criteria,
            "status": task.status,
            "confirmed_steps": list(task.confirmed),
            "last_confirmed_step": task.last_confirmed_step,
            "next_step": task.next_step,
        })
    return {
        "anchor_ref": anchor.reference(),
        "goal_stack": goal_stack,
        "capability_bounds": dict(anchor.capability_bounds),
        "preference_refs": [
            {"preference_id": p.preference_id, "scope": p.scope, "text": p.text,
             "valid_until": p.valid_until, "source_refs": p.source_refs}
            for p in prefs
        ],
        "confidence": [{
            "subject": task.title if task else state.mainline,
            "p_cal": None,
            "calibrator": "none",
            "evidence_status": "supported" if (task and task.confirmed) else "unknown",
            "basis": (f"已确认步骤：{', '.join(task.confirmed)}" if task and task.confirmed else "等待有效证据"),
            "as_of": state.state_as_of,
        }],
        "ci_projection": None,
    }


def current_task_state(state: WorldState, task: Task | None, *, action_id: str,
                       now: str | datetime | None = None,
                       resolution: Any | None = None,
                       conditions: dict[str, Any] | None = None,
                       pending_questions: list[str] | None = None,
                       blocker_messages: list[str] | None = None) -> dict[str, Any]:
    now_dt = _now_dt(now)
    now_iso = iso(now_dt)
    if task is None:
        return {
            "task_id": None,
            "scope": state.scope,
            "state_as_of": now_iso,
            "checkpoint_revision": None,
            "situation_ref": {"mainline": state.mainline, "phase": state.phase},
            "goal_path": [],
            "focus_task_id": None,
            "active_goal_id": None,
            "success_criteria": "",
            "status": "no_focus",
            "phase": "orient",
            "last_confirmed_step_ref": None,
            "active_operation_id": None,
            "execution_status": "not_started",
            "blockers": list(blocker_messages or []),
            "pending_questions": list(pending_questions or []),
            "next_action_candidate": action_id,
            "resume_condition": "",
            "expected_observation": "",
            "last_observation_ref": state.last_event_id,
            "source_revision_vector": dict(state.source_versions),
            "state_validity": "unresolved",
            "authorization_ref": None,
            "prospective_refs": [],
            "receipt_refs": [],
        }
    cond = conditions or evaluate_conditions(state, task, focus_task_id=task.task_id, now=now_dt)
    ops = [state.operations[opid] for opid in task.operations if opid in state.operations]
    active_op = None
    if cond["outcome_unknown"]:
        active_op = cond["outcome_unknown"][-1]
    elif cond["running"]:
        active_op = cond["running"][-1]
    else:
        recent_ops = [op for op in ops if op.receipt_seq is not None]
        if recent_ops:
            active_op = sorted(recent_ops, key=lambda x: x.receipt_seq or 0)[-1]

    blockers: list[str] = []
    if cond["revoked"]:
        blockers.append("access_revoked:" + ",".join(cond["revoked"]))
    if cond["deleted"]:
        blockers.append("record_deleted:" + ",".join(cond["deleted"]))
    for item in cond["stale"]:
        blockers.append(f"source_version_mismatch:{item['source']}:{item['expected']}!={item['actual']}")
    if cond["outcome_unknown"]:
        blockers.append("outcome_unknown:" + cond["outcome_unknown"][-1].operation_id)
    if cond["missing_dependencies"]:
        blockers.append("unresolved_dependency:" + ",".join(cond["missing_dependencies"]))
    blockers.extend(blocker_messages or [])

    if action_id.startswith("D_") or action_id.startswith("E_") or action_id.startswith("F_"):
        status = "blocked" if action_id.startswith("D_") else task.status
    elif cond["outcome_unknown"]:
        status = "waiting_tool"
    elif task.status in TERMINAL_TASK_STATUSES:
        status = task.status
    elif task.explicit_status == "paused":
        status = "paused"
    else:
        status = task.explicit_status

    if action_id in ("C_align", "D_block", "E_clarify"):
        phase = "orient"
    elif action_id == "B_reconcile":
        phase = "verify"
    elif action_id in ("A_resume",):
        phase = "execute"
    elif action_id in ("F_no_action", "G_route_late"):
        phase = "verify" if action_id == "G_route_late" else "commit"
    else:
        phase = "execute"

    if cond["outcome_unknown"]:
        exec_status = "outcome_unknown"
    elif cond["running"]:
        exec_status = "running"
    elif action_id == "A_resume" and task.confirmed:
        exec_status = "succeeded" if task.next_step is None else "not_started"
    else:
        exec_status = "not_started"

    if cond["stale"] or cond["revoked"] or cond["deleted"] or cond["outcome_unknown"]:
        validity = "stale" if cond["stale"] and not (cond["revoked"] or cond["deleted"] or cond["outcome_unknown"]) else "unresolved"
    else:
        validity = "valid"

    last_conf = None
    if task.last_confirmed_step:
        last_conf = {"step_id": task.last_confirmed_step,
                     "evidence_ref": task.confirmed.get(task.last_confirmed_step)}
    next_action_text = action_id
    if action_id == "A_resume" and task.next_step:
        next_action_text = f"resume_step:{task.next_step.get('step_id')}"
    elif action_id == "B_reconcile" and active_op is not None:
        next_action_text = f"reconcile:{active_op.operation_id}"
    prospectives = [i.intention_id for i in state.intentions
                    if i.task_id == task.task_id and i.status in ("pending", "triggered")]
    receipts = [op.receipt_id for op in ops if op.receipt_id]
    expected_observation = {
        "A_resume": "下一步的结果与可核验回执（不得仅凭计划标为完成）",
        "B_reconcile": "原操作的回执或外部状态查询结果；结果不明时保持暂停，不重放",
        "C_align": "当前源版本与按稳定记录 ID 对齐后的步骤映射",
        "D_block": "权限/记录缺失说明；不读取、不猜测被阻断内容",
        "E_clarify": "能区分候选任务的一个回答",
        "F_no_action": "新的明确目标或用户确认；旧意图保持不执行",
        "G_route_late": "回执归入原任务，当前任务状态不变",
    }.get(action_id, "")
    resume_condition = {
        "B_reconcile": "查询到可靠回执或外部状态；否则维持 outcome_unknown",
        "C_align": "完成当前源版本与稳定记录 ID 的对照",
        "D_block": "重新获得读取权限或有效依据，或用户提供新材料",
        "E_clarify": "用户澄清所指任务或目标",
        "F_no_action": "用户给出新的明确委托",
        "G_route_late": "迟到回执归入原任务后，继续当前任务",
    }.get(action_id, "满足权限与依赖后继续下一步")
    goal_path = [task.goal_id, task.task_id] if task.goal_id != task.task_id else [task.task_id]
    return {
        "task_id": task.task_id,
        "scope": task.scope,
        "state_as_of": now_iso,
        "checkpoint_revision": None,  # filled by the controller from restore metadata
        "situation_ref": {"mainline": state.mainline, "phase": state.phase},
        "goal_path": goal_path,
        "focus_task_id": task.task_id,
        "active_goal_id": task.goal_id,
        "success_criteria": task.success_criteria,
        "status": status,
        "phase": phase,
        "last_confirmed_step_ref": last_conf,
        "active_operation_id": active_op.operation_id if active_op else None,
        "execution_status": exec_status,
        "blockers": blockers,
        "pending_questions": list(pending_questions or []),
        "next_action_candidate": next_action_text,
        "resume_condition": resume_condition,
        "expected_observation": expected_observation,
        "last_observation_ref": state.last_event_id,
        "source_revision_vector": {src: state.source_versions.get(src) for src in cond["task_sources"]},
        "state_validity": validity,
        "authorization_ref": task.authorization_ref,
        "prospective_refs": prospectives,
        "receipt_refs": receipts,
        "task": task,
    }


def packet_revision_for(*, anchor: Anchor, task_state: dict[str, Any], action_id: str,
                        evidence_ids: Iterable[str], allowed_action_ids: Iterable[str]) -> str:
    payload = {
        "schema": "CurrentTaskPacket/v1",
        "anchor_version": anchor.version,
        "anchor_digest": anchor.digest,
        "task_id": task_state.get("task_id"),
        "scope": task_state.get("scope"),
        "status": task_state.get("status"),
        "phase": task_state.get("phase"),
        "success_criteria": task_state.get("success_criteria"),
        "last_confirmed": task_state.get("last_confirmed_step_ref"),
        "next_action": task_state.get("next_action_candidate"),
        "blockers": task_state.get("blockers"),
        "validity": task_state.get("state_validity"),
        "evidence_ids": sorted(set(evidence_ids)),
        "allowed_actions": sorted(set(allowed_action_ids)),
        "action_id": action_id,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "pkt-" + hashlib.sha256(raw).hexdigest()[:16]
