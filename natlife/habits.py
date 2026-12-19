"""Natlife habit/path library and fast-vs-deliberate arbitration.

A3 acceptance prototype:
- habits are context-specific chunks: cues -> expert subset/path + expected outcome,
  with success/failure counts, P/A signals, version, expiry and rollback;
- habits form only from repeated *verified* successful traces; a single success or
  unverified trace does not activate a habit;
- fast path is chosen only when P/A are healthy and no conflict/novelty/uncertainty/
  HCE/confusion/context-shift/outcome-anomaly signal demands verification or
  deliberation;
- safety/permissions are an external gate: permission_ok=False blocks even a
  perfectly matching habit;
- habits can fail, be retired, expired, reset, and rolled back.

This module does not implement a full deliberative planner; it returns a
`HabitDecision` telling the runtime whether to take the habit path, verify,
clarify, deliberate, or block, and with what step budget.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from fusion.memory import iso, parse_iso, utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS habits (
    habit_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    cues TEXT NOT NULL,
    context_signature TEXT NOT NULL DEFAULT '',
    expert_ids TEXT NOT NULL,
    path TEXT NOT NULL DEFAULT '',
    expected_outcome TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'candidate',
    success_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    p_value REAL NOT NULL DEFAULT 0.5,
    a_value REAL NOT NULL DEFAULT 0.5,
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_used TEXT,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS habit_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    habit_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    snapshot TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS habit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    habit_id TEXT,
    scope TEXT,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_habits_scope_status ON habits(scope, status);
"""

STATUS_CANDIDATE = "candidate"
STATUS_ACTIVE = "active"
STATUS_RETIRED = "retired"
STATUS_EXPIRED = "expired"


def normalize_cues(cues: Iterable[str] | str) -> list[str]:
    raw = [cues] if isinstance(cues, str) else list(cues)
    out: list[str] = []
    for c in raw:
        s = str(c).strip().lower()
        if s and s not in out:
            out.append(s)
    return out


@dataclass
class Habit:
    habit_id: str
    scope: str
    cues: list[str]
    context_signature: str
    expert_ids: list[int]
    path: str
    expected_outcome: str
    status: str
    success_count: int
    failure_count: int
    p_value: float
    a_value: float
    version: int
    created_at: str
    updated_at: str
    last_used: str | None = None
    expires_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Habit":
        return cls(
            habit_id=str(row["habit_id"]), scope=str(row["scope"]),
            cues=json.loads(row["cues"]), context_signature=str(row["context_signature"]),
            expert_ids=[int(x) for x in json.loads(row["expert_ids"])],
            path=str(row["path"]), expected_outcome=str(row["expected_outcome"]),
            status=str(row["status"]), success_count=int(row["success_count"]),
            failure_count=int(row["failure_count"]), p_value=float(row["p_value"]),
            a_value=float(row["a_value"]), version=int(row["version"]),
            created_at=str(row["created_at"]), updated_at=str(row["updated_at"]),
            last_used=row["last_used"], expires_at=row["expires_at"],
        )


@dataclass
class HabitDecision:
    mode: str                      # habit | deliberate | verify | clarify | blocked
    reason: str
    habit: dict[str, Any] | None
    expert_ids: list[int]
    path: str
    score: float
    steps_budget: int
    signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HabitLibrary:
    """SQLite-backed, versioned habit store."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = Path(path) if str(path) != ":memory:" else path
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _event(self, event_type: str, *, habit_id: str | None = None, scope: str | None = None,
               payload: dict[str, Any] | None = None, ts: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO habit_events(habit_id,scope,event_type,payload,ts) VALUES(?,?,?,?,?)",
            (habit_id, scope, event_type, json.dumps(payload or {}, ensure_ascii=False), ts or iso()),
        )

    def _save(self, habit: Habit, *, event_type: str = "update", payload: dict[str, Any] | None = None,
              now: str | None = None) -> Habit:
        ts = iso(now)
        habit.updated_at = ts
        self.conn.execute(
            "INSERT INTO habits(habit_id,scope,cues,context_signature,expert_ids,path,expected_outcome,"
            "status,success_count,failure_count,p_value,a_value,version,created_at,updated_at,"
            "last_used,expires_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(habit_id) DO UPDATE SET cues=excluded.cues, context_signature=excluded.context_signature,"
            "expert_ids=excluded.expert_ids, path=excluded.path, expected_outcome=excluded.expected_outcome,"
            "status=excluded.status, success_count=excluded.success_count, failure_count=excluded.failure_count,"
            "p_value=excluded.p_value, a_value=excluded.a_value, version=excluded.version,"
            "updated_at=excluded.updated_at, last_used=excluded.last_used, expires_at=excluded.expires_at",
            (habit.habit_id, habit.scope, json.dumps(habit.cues, ensure_ascii=False),
             habit.context_signature, json.dumps(habit.expert_ids), habit.path, habit.expected_outcome,
             habit.status, habit.success_count, habit.failure_count, habit.p_value, habit.a_value,
             habit.version, habit.created_at, habit.updated_at, habit.last_used, habit.expires_at),
        )
        self.conn.execute(
            "INSERT INTO habit_history(habit_id,version,snapshot,ts) VALUES(?,?,?,?)",
            (habit.habit_id, habit.version, json.dumps(habit.to_dict(), ensure_ascii=False), ts),
        )
        self._event(event_type, habit_id=habit.habit_id, scope=habit.scope,
                    payload={"version": habit.version, "status": habit.status,
                             "p_value": habit.p_value, **(payload or {})}, ts=ts)
        self.conn.commit()
        return habit

    def get(self, habit_id: str) -> Habit | None:
        row = self.conn.execute("SELECT * FROM habits WHERE habit_id=?", (habit_id,)).fetchone()
        return Habit.from_row(row) if row is not None else None

    def list(self, scope: str | None = None, status: str | None = None) -> list[Habit]:
        sql = "SELECT * FROM habits WHERE 1=1"
        args: list[Any] = []
        if scope is not None:
            sql += " AND scope=?"
            args.append(scope)
        if status is not None:
            sql += " AND status=?"
            args.append(status)
        sql += " ORDER BY created_at, habit_id"
        return [Habit.from_row(r) for r in self.conn.execute(sql, args)]

    def _find_open(self, scope: str, cues: list[str], context_signature: str) -> Habit | None:
        key = set(cues)
        for h in self.list(scope=scope):
            if h.status in (STATUS_RETIRED, STATUS_EXPIRED):
                continue
            if set(h.cues) == key and h.context_signature == context_signature:
                return h
        return None

    @staticmethod
    def _p_value(success: int, failure: int) -> float:
        return round((success + 1.0) / (success + failure + 2.0), 4)

    def _apply_outcome(self, habit: Habit, *, success: bool, verified: bool,
                       a_value: float | None, now: str | None,
                       min_successes: int, min_p: float) -> Habit:
        ts = iso(now)
        if not verified:
            self._event("ignored_unverified", habit_id=habit.habit_id, scope=habit.scope,
                        payload={"success": success}, ts=ts)
            self.conn.commit()
            return habit
        if success:
            habit.success_count += 1
        else:
            habit.failure_count += 1
        habit.p_value = self._p_value(habit.success_count, habit.failure_count)
        if a_value is not None:
            av = max(0.0, min(1.0, float(a_value)))
            habit.a_value = round(0.7 * habit.a_value + 0.3 * av, 4)
        if success:
            if habit.success_count >= min_successes and habit.p_value >= min_p:
                habit.status = STATUS_ACTIVE
            elif habit.status == STATUS_ACTIVE and habit.p_value < min_p:
                habit.status = STATUS_CANDIDATE
        else:
            if habit.status == STATUS_ACTIVE and (habit.p_value < min_p or habit.failure_count >= 2):
                habit.status = STATUS_CANDIDATE
            if habit.failure_count >= 2 and habit.p_value <= 0.5:
                habit.status = STATUS_RETIRED
        habit.version += 1
        return self._save(habit, event_type="success" if success else "failure",
                          payload={"verified": verified}, now=now)

    def observe_trace(self, *, scope: str, cues: Iterable[str] | str, expert_ids: Iterable[int],
                      success: bool, verified: bool, path: str = "",
                      expected_outcome: str = "", context_signature: str = "",
                      a_value: float | None = None, expires_at: str | None = None,
                      now: str | datetime | None = None,
                      min_successes: int = 2, min_p: float = 0.7) -> dict[str, Any]:
        """Form/update a habit from a trace. Only verified successes can activate."""
        cue_list = normalize_cues(cues)
        if not cue_list:
            raise ValueError("cues must be non-empty")
        ts = iso(now)
        if not verified:
            self._event("ignored_unverified", scope=scope,
                        payload={"cues": cue_list, "success": success}, ts=ts)
            self.conn.commit()
            return {"habit": None, "created": False, "ignored": True, "reason": "unverified"}
        existing = self._find_open(scope, cue_list, context_signature)
        if existing is None:
            if not success:
                self._event("ignored_failure_no_habit", scope=scope,
                            payload={"cues": cue_list}, ts=ts)
                self.conn.commit()
                return {"habit": None, "created": False, "ignored": True,
                        "reason": "failure_without_habit"}
            eids = [int(x) for x in expert_ids]
            habit = Habit(
                habit_id=f"habit_{uuid.uuid4().hex[:12]}", scope=scope, cues=cue_list,
                context_signature=context_signature, expert_ids=eids, path=path,
                expected_outcome=expected_outcome, status=STATUS_CANDIDATE,
                success_count=0, failure_count=0, p_value=0.5, a_value=0.5,
                version=1, created_at=ts, updated_at=ts, expires_at=expires_at,
            )
            self.conn.execute(
                "INSERT INTO habits(habit_id,scope,cues,context_signature,expert_ids,path,expected_outcome,"
                "status,success_count,failure_count,p_value,a_value,version,created_at,updated_at,"
                "last_used,expires_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (habit.habit_id, habit.scope, json.dumps(habit.cues, ensure_ascii=False),
                 habit.context_signature, json.dumps(habit.expert_ids), habit.path,
                 habit.expected_outcome, habit.status, 0, 0, habit.p_value, habit.a_value,
                 habit.version, habit.created_at, habit.updated_at, None, habit.expires_at),
            )
            self.conn.execute(
                "INSERT INTO habit_history(habit_id,version,snapshot,ts) VALUES(?,?,?,?)",
                (habit.habit_id, 1, json.dumps(habit.to_dict(), ensure_ascii=False), ts),
            )
            self._event("created", habit_id=habit.habit_id, scope=scope,
                        payload={"cues": cue_list}, ts=ts)
            self.conn.commit()
            created = True
        else:
            habit = existing
            created = False
        updated = self._apply_outcome(habit, success=success, verified=True,
                                      a_value=a_value, now=ts,
                                      min_successes=min_successes, min_p=min_p)
        return {"habit": updated.to_dict(), "created": created, "ignored": False,
                "active": updated.status == STATUS_ACTIVE}

    def record_outcome(self, habit_id: str, success: bool, *, verified: bool = True,
                       a_value: float | None = None, now: str | datetime | None = None,
                       min_successes: int = 2, min_p: float = 0.7) -> Habit | None:
        habit = self.get(habit_id)
        if habit is None:
            return None
        if habit.status in (STATUS_RETIRED, STATUS_EXPIRED):
            return habit
        return self._apply_outcome(habit, success=success, verified=verified,
                                   a_value=a_value, now=now,
                                   min_successes=min_successes, min_p=min_p)

    def match(self, cues: Iterable[str] | str, *, scope: str = "personal",
              now: str | datetime | None = None, min_overlap: float = 0.5) -> dict[str, Any]:
        q = set(normalize_cues(cues))
        now_dt = parse_iso(iso(now)) or utcnow()
        if not q:
            return {"habit": None, "score": 0.0, "ambiguous": False, "candidates": []}
        cands: list[dict[str, Any]] = []
        for h in self.list(scope=scope, status=STATUS_ACTIVE):
            if h.expires_at and parse_iso(h.expires_at) <= now_dt:
                continue
            overlap = len(q & set(h.cues)) / max(1, len(q))
            if overlap < min_overlap:
                continue
            score = round(0.7 * overlap + 0.3 * h.p_value, 4)
            cands.append({"habit": h, "score": score, "overlap": round(overlap, 4)})
        cands.sort(key=lambda x: (-x["score"], x["habit"].habit_id))
        if not cands:
            return {"habit": None, "score": 0.0, "ambiguous": False, "candidates": []}
        best = cands[0]
        ambiguous = False
        if len(cands) > 1:
            second = cands[1]
            if abs(best["score"] - second["score"]) <= 0.05:
                b, s = best["habit"], second["habit"]
                if b.expert_ids != s.expert_ids or b.path != s.path:
                    ambiguous = True
        return {"habit": best["habit"], "score": best["score"], "ambiguous": ambiguous,
                "candidates": cands}

    def retire(self, habit_id: str, *, reason: str = "retired", now: str | datetime | None = None) -> Habit | None:
        habit = self.get(habit_id)
        if habit is None:
            return None
        habit.status = STATUS_RETIRED
        habit.version += 1
        return self._save(habit, event_type="retired", payload={"reason": reason}, now=now)

    def expire_due(self, *, now: str | datetime | None = None) -> list[str]:
        now_dt = parse_iso(iso(now)) or utcnow()
        expired: list[str] = []
        for h in self.list(status=STATUS_ACTIVE):
            if h.expires_at and parse_iso(h.expires_at) <= now_dt:
                h.status = STATUS_EXPIRED
                h.version += 1
                self._save(h, event_type="expired", now=iso(now_dt))
                expired.append(h.habit_id)
        return expired

    def reset_scope(self, scope: str = "personal", *, reason: str = "user_reset",
                    now: str | datetime | None = None) -> list[str]:
        changed: list[str] = []
        for h in self.list(scope=scope):
            if h.status in (STATUS_ACTIVE, STATUS_CANDIDATE):
                h.status = STATUS_RETIRED
                h.version += 1
                self._save(h, event_type="reset", payload={"reason": reason}, now=now)
                changed.append(h.habit_id)
        return changed

    def history(self, habit_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT version,snapshot,ts FROM habit_history WHERE habit_id=? ORDER BY history_id",
            (habit_id,)).fetchall()
        return [{"version": int(r["version"]), "snapshot": json.loads(r["snapshot"]), "ts": r["ts"]}
                for r in rows]

    def events(self, habit_id: str | None = None) -> list[dict[str, Any]]:
        if habit_id is None:
            rows = self.conn.execute("SELECT * FROM habit_events ORDER BY event_id").fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM habit_events WHERE habit_id=? ORDER BY event_id",
                                     (habit_id,)).fetchall()
        return [{"event_id": int(r["event_id"]), "habit_id": r["habit_id"], "scope": r["scope"],
                 "event_type": r["event_type"], "payload": json.loads(r["payload"]), "ts": r["ts"]}
                for r in rows]

    def rollback(self, habit_id: str, version: int, *, now: str | datetime | None = None) -> Habit | None:
        current = self.get(habit_id)
        if current is None:
            return None
        rows = self.conn.execute(
            "SELECT snapshot FROM habit_history WHERE habit_id=? AND version=? ORDER BY history_id LIMIT 1",
            (habit_id, int(version))).fetchall()
        if not rows:
            return None
        snap = json.loads(rows[0]["snapshot"])
        restored = Habit(
            habit_id=current.habit_id, scope=snap["scope"], cues=list(snap["cues"]),
            context_signature=snap.get("context_signature", ""),
            expert_ids=[int(x) for x in snap["expert_ids"]], path=snap.get("path", ""),
            expected_outcome=snap.get("expected_outcome", ""), status=snap["status"],
            success_count=int(snap["success_count"]), failure_count=int(snap["failure_count"]),
            p_value=float(snap["p_value"]), a_value=float(snap["a_value"]),
            version=current.version + 1, created_at=current.created_at,
            updated_at=current.updated_at, last_used=snap.get("last_used"),
            expires_at=snap.get("expires_at"),
        )
        return self._save(restored, event_type="rollback",
                          payload={"restored_version": int(version)}, now=now)


class HabitArbiter:
    """Fast habit vs deliberate/verify/clarify/blocked arbitration."""

    def __init__(self, library: HabitLibrary, *, min_p: float = 0.7, min_a: float = 0.3,
                 max_uncertainty: float = 0.35, max_hce: float = 0.4,
                 max_confusion: float = 0.4, max_novelty: float = 0.6,
                 habit_steps: int = 1, deliberate_steps: int = 4) -> None:
        self.library = library
        self.min_p = min_p
        self.min_a = min_a
        self.max_uncertainty = max_uncertainty
        self.max_hce = max_hce
        self.max_confusion = max_confusion
        self.max_novelty = max_novelty
        self.habit_steps = habit_steps
        self.deliberate_steps = deliberate_steps

    @staticmethod
    def _signals(signals: dict[str, Any] | None) -> dict[str, Any]:
        sig = {
            "permission_ok": True, "uncertainty": 0.0, "hce": 0.0, "confusion": 0.0,
            "novelty": 0.0, "conflict": False, "context_shift": False,
            "outcome_anomaly": False, "p_override": None, "a_override": None,
        }
        sig.update(signals or {})
        return sig

    def decide(self, cues: Iterable[str] | str, *, scope: str = "personal",
               signals: dict[str, Any] | None = None,
               now: str | datetime | None = None) -> HabitDecision:
        sig = self._signals(signals)
        if not sig["permission_ok"]:
            return HabitDecision("blocked", "external_gate", None, [], "", 0.0, 0, sig)
        match = self.library.match(cues, scope=scope, now=now)
        habit = match["habit"]
        if habit is None:
            return HabitDecision("deliberate", "no_habit", None, [], "", 0.0,
                                 self.deliberate_steps, sig)
        hd = habit.to_dict()
        if match["ambiguous"]:
            return HabitDecision("clarify", "ambiguous_habit", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        if sig["conflict"]:
            return HabitDecision("verify", "conflicting_evidence", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        if sig["context_shift"] or sig["outcome_anomaly"]:
            reason = "context_shift" if sig["context_shift"] else "outcome_anomaly"
            return HabitDecision("deliberate", reason, hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        if float(sig["novelty"]) > self.max_novelty:
            return HabitDecision("deliberate", "novel_context", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        if float(sig["uncertainty"]) > self.max_uncertainty:
            return HabitDecision("deliberate", "high_uncertainty", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        if float(sig["hce"]) > self.max_hce or float(sig["confusion"]) > self.max_confusion:
            return HabitDecision("verify", "high_hce_or_confusion", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        p = habit.p_value if sig["p_override"] is None else float(sig["p_override"])
        a = habit.a_value if sig["a_override"] is None else float(sig["a_override"])
        if p < self.min_p or a < self.min_a:
            return HabitDecision("deliberate", "low_p_or_a", hd, [], "", match["score"],
                                 self.deliberate_steps, sig)
        return HabitDecision("habit", "habit_match", hd, list(habit.expert_ids), habit.path,
                             match["score"], self.habit_steps, sig)

    def record_outcome(self, decision: HabitDecision, success: bool, *, verified: bool = True,
                       a_value: float | None = None,
                       now: str | datetime | None = None) -> Habit | None:
        # Only outcomes actually produced via the habit fast path update habit P/A.
        if decision.mode != "habit" or not decision.habit:
            return None
        return self.library.record_outcome(decision.habit["habit_id"], success,
                                           verified=verified, a_value=a_value, now=now)
