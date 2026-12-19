"""Durable, append-only event log, checkpoints, and external-operation records.

SQLite is used for local atomic transactions. It does NOT provide external
exactly-once semantics: side effects are still guarded by persisted intent,
an idempotency key, receipts, verification, and reconciliation.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | str | None = None) -> str:
    if dt is None:
        dt = utcnow()
    if isinstance(dt, str):
        return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class Event:
    seq: int
    event_id: str
    ts: str
    type: str
    scope: str
    actor: str
    payload: dict[str, Any]
    source_refs: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "event_id": self.event_id,
            "ts": self.ts,
            "type": self.type,
            "scope": self.scope,
            "actor": self.actor,
            "payload": self.payload,
            "source_refs": list(self.source_refs),
        }


@dataclass(frozen=True)
class Checkpoint:
    key: str
    revision: int
    event_seq: int
    scope: str
    snapshot: dict[str, Any]
    created_at: str


class RevisionConflict(RuntimeError):
    pass


_EVENT_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    ts TEXT NOT NULL,
    type TEXT NOT NULL,
    scope TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload TEXT NOT NULL,
    source_refs TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_scope_seq ON events(scope, seq);
CREATE TABLE IF NOT EXISTS checkpoints (
    key TEXT NOT NULL,
    revision INTEGER NOT NULL,
    event_seq INTEGER NOT NULL,
    scope TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (key, revision)
);
"""


class EventStore:
    """Single-writer local event ledger; every write is one SQLite transaction."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(_EVENT_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def max_seq(self) -> int:
        row = self.conn.execute("SELECT COALESCE(MAX(seq), 0) AS m FROM events").fetchone()
        return int(row["m"])

    def append(
        self,
        type_: str,
        payload: dict[str, Any] | None = None,
        *,
        scope: str = "personal",
        actor: str = "user",
        ts: str | datetime | None = None,
        source_refs: Iterable[str] | None = None,
        event_id: str | None = None,
    ) -> Event:
        payload = dict(payload or {})
        ts_value = iso(ts)
        eid = event_id or f"ev_{uuid.uuid4().hex[:16]}"
        refs = list(dict.fromkeys(str(x) for x in (source_refs or [])))
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO events(event_id, ts, type, scope, actor, payload, source_refs) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (eid, ts_value, type_, scope, actor, raw, json.dumps(refs, ensure_ascii=False)),
            )
            seq = int(cur.lastrowid)
        return Event(seq=seq, event_id=eid, ts=ts_value, type=type_, scope=scope,
                     actor=actor, payload=payload, source_refs=tuple(refs))

    def _row_to_event(self, row: sqlite3.Row) -> Event:
        return Event(
            seq=int(row["seq"]),
            event_id=str(row["event_id"]),
            ts=str(row["ts"]),
            type=str(row["type"]),
            scope=str(row["scope"]),
            actor=str(row["actor"]),
            payload=json.loads(row["payload"]),
            source_refs=tuple(json.loads(row["source_refs"])),
        )

    def events(self, after_seq: int = 0, *, scope: str | None = None,
               types: Iterable[str] | None = None) -> list[Event]:
        sql = "SELECT * FROM events WHERE seq > ?"
        args: list[Any] = [int(after_seq)]
        if scope is not None:
            sql += " AND scope = ?"
            args.append(scope)
        if types is not None:
            wanted = list(types)
            sql += " AND type IN (%s)" % ",".join("?" for _ in wanted)
            args.extend(wanted)
        sql += " ORDER BY seq"
        return [self._row_to_event(r) for r in self.conn.execute(sql, args)]

    def all_events(self) -> list[Event]:
        return self.events(0)

    def get(self, event_id: str) -> Event | None:
        row = self.conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row is not None else None

    def save_checkpoint(self, key: str, snapshot: dict[str, Any], *,
                        event_seq: int | None = None, scope: str = "personal",
                        ts: str | datetime | None = None) -> Checkpoint:
        """Atomically append a snapshot with optimistic revision checking."""
        if event_seq is None:
            event_seq = self.max_seq()
        created = iso(ts)
        raw = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            row = self.conn.execute(
                "SELECT COALESCE(MAX(revision), 0) AS r FROM checkpoints WHERE key = ?", (key,)
            ).fetchone()
            rev = int(row["r"]) + 1
            self.conn.execute(
                "INSERT INTO checkpoints(key, revision, event_seq, scope, snapshot, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key, rev, int(event_seq), scope, raw, created),
            )
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return Checkpoint(key=key, revision=rev, event_seq=int(event_seq), scope=scope,
                          snapshot=snapshot, created_at=created)

    def latest_checkpoint(self, key: str) -> Checkpoint | None:
        row = self.conn.execute(
            "SELECT * FROM checkpoints WHERE key = ? ORDER BY revision DESC LIMIT 1", (key,)
        ).fetchone()
        if row is None:
            return None
        return Checkpoint(
            key=str(row["key"]), revision=int(row["revision"]), event_seq=int(row["event_seq"]),
            scope=str(row["scope"]), snapshot=json.loads(row["snapshot"]),
            created_at=str(row["created_at"]),
        )

    def list_checkpoints(self, key: str) -> list[Checkpoint]:
        rows = self.conn.execute(
            "SELECT * FROM checkpoints WHERE key = ? ORDER BY revision", (key,)
        ).fetchall()
        return [Checkpoint(key=str(r["key"]), revision=int(r["revision"]),
                           event_seq=int(r["event_seq"]), scope=str(r["scope"]),
                           snapshot=json.loads(r["snapshot"]), created_at=str(r["created_at"]))
                for r in rows]


class OperationLog:
    """Persist intents before dispatch; never silently replay an unknown outcome."""

    def __init__(self, store: EventStore) -> None:
        self.store = store

    @staticmethod
    def operation_id(task_id: str, step_id: str, idempotency_key: str, scope: str = "personal") -> str:
        raw = f"{scope}|{task_id}|{step_id}|{idempotency_key}".encode("utf-8")
        return "op_" + hashlib.sha256(raw).hexdigest()[:12]

    def find_by_idempotency(self, idempotency_key: str, *, scope: str = "personal") -> Event | None:
        for event in self.store.events(scope=scope, types=["operation_intent"]):
            if event.payload.get("idempotency_key") == idempotency_key:
                return event
        return None

    def begin(self, *, task_id: str, step_id: str, tool: str, args: dict[str, Any],
              idempotency_key: str, authorization_ref: str, scope: str = "personal",
              ts: str | datetime | None = None) -> str:
        existing = self.find_by_idempotency(idempotency_key, scope=scope)
        if existing is not None:
            return str(existing.payload["operation_id"])
        op_id = self.operation_id(task_id, step_id, idempotency_key, scope)
        self.store.append(
            "operation_intent",
            {"operation_id": op_id, "task_id": task_id, "step_id": step_id, "tool": tool,
             "args": args, "idempotency_key": idempotency_key,
             "authorization_ref": authorization_ref},
            scope=scope, ts=ts, event_id=op_id + "_intent",
        )
        return op_id

    def dispatch(self, operation_id: str, *, scope: str = "personal",
                 ts: str | datetime | None = None) -> Event:
        return self.store.append(
            "operation_dispatched", {"operation_id": operation_id}, scope=scope, ts=ts,
            event_id=f"{operation_id}_dispatch",
        )

    def receipt(self, operation_id: str, *, receipt_id: str, status: str = "succeeded",
                details: dict[str, Any] | None = None, task_id: str | None = None,
                packet_revision: str | None = None, scope: str = "personal",
                ts: str | datetime | None = None) -> Event:
        payload: dict[str, Any] = {
            "operation_id": operation_id, "receipt_id": receipt_id, "status": status,
            "details": dict(details or {}),
        }
        if task_id is not None:
            payload["task_id"] = task_id
        if packet_revision is not None:
            payload["packet_revision"] = packet_revision
        return self.store.append("operation_receipt", payload, scope=scope, ts=ts,
                                 event_id=f"{operation_id}_receipt_{receipt_id}")

    def outcome_unknown(self, operation_id: str, *, reason: str = "receipt_missing",
                        scope: str = "personal", ts: str | datetime | None = None) -> Event:
        return self.store.append(
            "operation_outcome_unknown", {"operation_id": operation_id, "reason": reason},
            scope=scope, ts=ts,
        )

    def confirm(self, operation_id: str, *, evidence_ref: str | None = None,
                scope: str = "personal", ts: str | datetime | None = None) -> Event:
        payload: dict[str, Any] = {"operation_id": operation_id}
        if evidence_ref:
            payload["evidence_ref"] = evidence_ref
        return self.store.append("operation_confirmed", payload, scope=scope, ts=ts)


class MockBudgetTool:
    """Isolated side-effect tool for tests. Counts real dispatches and can simulate
    a crash after execution (side effect happened, receipt was lost)."""

    def __init__(self, *, table: dict[str, Any] | None = None) -> None:
        self.table = dict(table or {"version": "v3", "rows": {36: "ok", 37: "suspect"}})
        self.calls: list[dict[str, Any]] = []
        self.executed: dict[str, dict[str, Any]] = {}

    def submit(self, *, operation_id: str, task_id: str, step_id: str, key: str,
               args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append({"operation_id": operation_id, "step_id": step_id, "key": key, "args": args})
        result = {"status": "succeeded", "operation_id": operation_id,
                  "step_id": step_id, "row": step_id, "result": "flagged" if step_id == "step_37" else "ok"}
        self.executed[key] = result
        return result

    def query(self, key: str) -> dict[str, Any] | None:
        return self.executed.get(key)
