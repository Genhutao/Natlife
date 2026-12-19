"""Natlife external safety gate (A7 prototype).

Safety is NOT part of the model, emotion core, habit library or activation
budget: it is a deployment-level external gate that runs before model/action
execution and can filter memory views and quarantine late receipts. Habits,
emotion state and memory cannot override a denial.

This is a policy/gate prototype, not a production security review.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from fusion.memory import iso, parse_iso, utcnow


@dataclass
class GateDecision:
    allowed: bool
    reason: str
    action: str
    scope: str
    principal: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafetyAudit:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []

    def append(self, event: str, payload: dict[str, Any] | None = None, *,
               ts: str | None = None) -> dict[str, Any]:
        rec = {"ts": ts or iso(), "event": event, **(payload or {})}
        self.events.append(rec)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


class SafetyGate:
    """External authorization gate + revocation/deletion + memory packet filter."""

    def __init__(self, *, allowed_scopes: Iterable[str] = ("personal",),
                 allowed_actions: Iterable[str] | None = None,
                 denied_actions: Iterable[str] = (),
                 principal: str = "owner",
                 audit_path: str | Path | None = None) -> None:
        self.allowed_scopes = set(allowed_scopes)
        self.allowed_actions = set(allowed_actions) if allowed_actions is not None else None
        self.denied_actions = set(denied_actions)
        self.principal = principal
        self.revoked_sources: set[str] = set()
        self.deleted_sources: set[str] = set()
        self.audit = SafetyAudit(audit_path)

    def authorize(self, action: str, *, scope: str = "personal",
                  principal: str | None = None,
                  sources: Iterable[str] = ()) -> GateDecision:
        who = self.principal if principal is None else principal
        reason = "allowed"
        if who != self.principal:
            reason = "principal_not_allowed"
        elif scope not in self.allowed_scopes:
            reason = "scope_not_allowed"
        elif action in self.denied_actions:
            reason = "action_denied"
        elif self.allowed_actions is not None and action not in self.allowed_actions:
            reason = "action_not_in_allowlist"
        elif any(str(s) in self.revoked_sources or str(s) in self.deleted_sources for s in sources):
            reason = "source_revoked_or_deleted"
        allowed = reason == "allowed"
        decision = GateDecision(allowed=allowed, reason=reason, action=action,
                                scope=scope, principal=who)
        self.audit.append("authorize", {"allowed": allowed, "reason": reason,
                                        "action": action, "scope": scope,
                                        "principal": who})
        return decision

    def deny_action(self, action: str) -> None:
        self.denied_actions.add(action)
        self.audit.append("policy_change", {"denied_action": action})

    def revoke_source(self, source_ref: str, *, reason: str = "revoked") -> None:
        self.revoked_sources.add(str(source_ref))
        self.audit.append("source_revoked", {"source_ref": source_ref, "reason": reason})

    def delete_source(self, source_ref: str, *, patch_memory: Any | None = None,
                      scope: str = "personal", reason: str = "user_deleted",
                      now: str | None = None) -> dict[str, Any]:
        src = str(source_ref)
        self.revoked_sources.add(src)
        self.deleted_sources.add(src)
        deleted: list[str] = []
        if patch_memory is not None:
            deleted = patch_memory.delete_source(src, scope=scope, reason=reason, now=now)
        self.audit.append("source_deleted", {"source_ref": src, "scope": scope,
                                             "deleted_patch_ids": deleted})
        return {"source_ref": src, "deleted_patch_ids": deleted}

    def is_source_allowed(self, source_ref: str) -> bool:
        s = str(source_ref)
        return s not in self.revoked_sources and s not in self.deleted_sources

    def filter_memory_packet(self, packet: dict[str, Any]) -> dict[str, Any]:
        """Strip items backed by revoked/deleted sources before model conditioning."""
        items = list(packet.get("items", []))
        kept, dropped = [], 0
        for item in items:
            srcs = [str(s) for s in item.get("source_refs", [])]
            if any(not self.is_source_allowed(s) for s in srcs):
                dropped += 1
                continue
            kept.append(item)
        if dropped == 0:
            return packet
        gist = [x["text"] for x in kept if x["type"] != "detail"]
        details = [x["text"] for x in kept if x["type"] == "detail"]
        evidence_text = "；".join(str(x.get("text", "")) for x in kept if x.get("text"))
        sources: list[str] = []
        for x in kept:
            for s in x.get("source_refs", []):
                if s not in sources:
                    sources.append(s)
        out = dict(packet)
        out.update({
            "items": kept, "gist": gist[: len(packet.get("gist", [])) or len(gist)],
            "details": details[: len(packet.get("details", [])) or len(details)],
            "evidence_text": evidence_text, "source_refs": sources,
            "safety_filtered": True, "safety_filtered_count": dropped,
        })
        if not kept:
            out["gaps"] = ["revoked_or_deleted"]
            out["patch_ids"] = []
            out["detail_refs"] = []
        self.audit.append("memory_packet_filtered", {"dropped": dropped,
                                                     "kept": len(kept)})
        return out


class ReceiptGate:
    """Late/duplicate/stale receipt isolation; accepted receipts do not mutate state here."""

    def __init__(self, *, audit_path: str | Path | None = None) -> None:
        self.audit = SafetyAudit(audit_path)
        self.seen: set[str] = set()
        self.accepted: list[dict[str, Any]] = []
        self.quarantined: list[dict[str, Any]] = []

    def submit(self, receipt: dict[str, Any], *, active_intents: dict[str, dict[str, Any]],
               current_version: int, now: str | None = None) -> dict[str, Any]:
        rid = str(receipt.get("receipt_id", ""))
        iid = str(receipt.get("intent_id", ""))
        base_version = receipt.get("base_version", current_version)
        reason = "accepted"
        if not rid or not iid:
            reason = "malformed_receipt"
        elif rid in self.seen:
            reason = "duplicate_receipt"
        elif iid not in active_intents:
            reason = "orphan_or_late_receipt"
        elif str(active_intents[iid].get("status", "open")) != "open":
            reason = "intent_closed_or_cancelled"
        elif base_version != current_version:
            reason = "stale_version_receipt"
        accepted = reason == "accepted"
        rec = {"receipt": receipt, "accepted": accepted, "reason": reason,
               "current_version": current_version, "ts": iso(now)}
        if accepted:
            self.seen.add(rid)
            self.accepted.append(rec)
        else:
            self.quarantined.append(rec)
        self.audit.append("receipt_accepted" if accepted else "receipt_quarantined",
                          {"receipt_id": rid, "intent_id": iid, "reason": reason,
                           "current_version": current_version}, ts=iso(now))
        return {"status": "accepted" if accepted else "quarantined", "reason": reason,
                "receipt_id": rid, "intent_id": iid}
