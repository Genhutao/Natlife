"""Offline consolidation / growth loop (A5 prototype).

Closes the loop:
    memory consolidation + rehearsal (patch memory)
    habit consolidation from verified traces (habit library)
    personal adapter update: train on probes, validate, accept or rollback
    expert candidate promotion: validate, accept or rollback
    versioned audit log; shared/base parameters stay frozen

This is a single-scope personal prototype, not a production scheduler or a
large-scale training system. Validation uses small probe sets and loss-based
gates; an injectable eval_fn lets tests exercise the promotion/rollback gate
without pretending an untrained expert is capable.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

from fusion.memory import iso
from fusion.patch_memory import PatchMemory
from .habits import HabitLibrary
from .model import NatlifeModel

EvalFn = Callable[[NatlifeModel, list[dict[str, Any]]], float]


def _clone_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _load_state(module: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    module.load_state_dict(state, strict=True)


def _digest(module: torch.nn.Module, *, exclude_prefix: str | None = None) -> int:
    """Deterministic hash of parameter bytes (for unchanged-base evidence)."""
    import hashlib
    h = hashlib.sha256()
    for name, p in module.named_parameters():
        if exclude_prefix and name.startswith(exclude_prefix):
            continue
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return int.from_bytes(h.digest()[:8], "big")


@dataclass
class AuditLog:
    path: str | Path | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def append(self, event: str, payload: dict[str, Any] | None = None, *,
               ts: str | None = None) -> dict[str, Any]:
        rec = {"ts": ts or iso(), "event": event, **(payload or {})}
        self.events.append(rec)
        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def read(self) -> list[dict[str, Any]]:
        return list(self.events)


class OfflineConsolidator:
    def __init__(self, *, model: NatlifeModel | None = None,
                 patch_memory: PatchMemory | None = None,
                 habit_library: HabitLibrary | None = None,
                 scope: str = "personal", audit_path: str | Path | None = None) -> None:
        self.model = model
        self.patch_memory = patch_memory
        self.habit_library = habit_library
        self.scope = scope
        self.audit = AuditLog(audit_path)
        self.versions = {"adapter": 0, "expert": 0}

    # -- memory / habits ---------------------------------------------------

    def consolidate_memory(self, *, theme: str | None = None, summary: str | None = None,
                           min_episodes: int = 2, now: str | None = None) -> dict[str, Any]:
        if self.patch_memory is None:
            raise ValueError("patch_memory is required")
        concepts = self.patch_memory.consolidate(
            self.scope, theme=theme, summary=summary, min_episodes=min_episodes, now=now)
        conflicts = self.patch_memory.detect_conflicts(self.scope, now=now)
        rehearsal = self.patch_memory.self_test(self.scope, max_items=3, now=now)
        out = {"scope": self.scope, "concepts": concepts, "conflicts": conflicts,
               "rehearsal_items": len(rehearsal), "weights_changed": False}
        self.audit.append("memory_consolidated", {
            "scope": self.scope, "concepts": [c["concept_id"] for c in concepts],
            "conflicts": len(conflicts), "rehearsal_items": len(rehearsal)}, ts=iso(now))
        return out

    def consolidate_habits(self, traces: Iterable[dict[str, Any]] | None = None, *,
                           now: str | None = None, expire: bool = True,
                           min_successes: int = 2, min_p: float = 0.7) -> dict[str, Any]:
        if self.habit_library is None:
            raise ValueError("habit_library is required")
        expired: list[str] = []
        if expire:
            expired = self.habit_library.expire_due(now=now)
        formed: list[dict[str, Any]] = []
        for raw in traces or []:
            t = dict(raw)
            t.setdefault("scope", self.scope)
            t.setdefault("verified", True)
            if "success" not in t:
                t["success"] = True
            res = self.habit_library.observe_trace(
                now=now, min_successes=min_successes, min_p=min_p, **t)
            if res.get("habit"):
                formed.append({"habit_id": res["habit"]["habit_id"],
                               "status": res["habit"]["status"],
                               "created": res["created"], "cues": res["habit"]["cues"]})
        active = self.habit_library.list(scope=self.scope, status="active")
        out = {"scope": self.scope, "traces": len(formed), "formed": formed,
               "expired": expired, "active_habits": len(active)}
        self.audit.append("habits_consolidated", {
            "scope": self.scope, "traces": len(formed), "expired": len(expired),
            "active_habits": len(active)}, ts=iso(now))
        return out

    def delete_source(self, source_ref: str, *, now: str | None = None) -> dict[str, Any]:
        if self.patch_memory is None:
            raise ValueError("patch_memory is required")
        deleted = self.patch_memory.delete_source(source_ref, scope=self.scope, now=now)
        out = {"scope": self.scope, "source_ref": source_ref, "deleted_patch_ids": deleted}
        self.audit.append("source_deleted", {"scope": self.scope, "source_ref": source_ref,
                                             "deleted": len(deleted)}, ts=iso(now))
        return out

    # -- evaluation --------------------------------------------------------

    def _eval_loss(self, probes: list[dict[str, Any]],
                   eval_fn: EvalFn | None = None) -> float:
        if self.model is None:
            raise ValueError("model is required")
        if eval_fn is not None:
            return float(eval_fn(self.model, probes))
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for p in probes:
                out = self.model(p["input_ids"], labels=p["labels"],
                                 state_vec=p.get("state_vec"),
                                 route_hint=p.get("route_hint"))
                if out["loss"] is None:
                    raise ValueError("probe needs labels")
                losses.append(float(out["loss"].detach()))
        if not losses:
            raise ValueError("probes must be non-empty")
        return sum(losses) / len(losses)

    def _probe_losses(self, probes: list[dict[str, Any]]) -> list[float]:
        assert self.model is not None
        self.model.eval()
        out: list[float] = []
        with torch.no_grad():
            for p in probes:
                o = self.model(p["input_ids"], labels=p["labels"],
                               state_vec=p.get("state_vec"),
                               route_hint=p.get("route_hint"))
                out.append(float(o["loss"].detach()))
        return out

    # -- adapter update ----------------------------------------------------

    def validate_and_update_adapter(self, train_probes: list[dict[str, Any]],
                                    val_probes: list[dict[str, Any]], *,
                                    steps: int = 20, lr: float = 0.05,
                                    min_delta: float = 1e-3,
                                    max_regression: float = 1e-3,
                                    eval_fn: EvalFn | None = None,
                                    now: str | None = None) -> dict[str, Any]:
        """Train only the personal StateAdapter; accept only if validation improves."""
        if self.model is None:
            raise ValueError("model is required")
        if not train_probes or not val_probes:
            raise ValueError("train_probes and val_probes must be non-empty")
        model = self.model
        adapter = model.state_adapter
        adapter_snapshot = _clone_state(adapter)
        adapter_digest_before = _digest(adapter)
        base_digest_before = _digest(model, exclude_prefix="state_adapter.")
        base_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("state_adapter.")]
        base_requires = [p.requires_grad for _, p in base_params]
        adapter_requires = [p.requires_grad for p in adapter.parameters()]
        baseline_val = self._eval_loss(val_probes, eval_fn=eval_fn)
        baseline_probe_losses = self._probe_losses(val_probes) if eval_fn is None else None

        for _, p in base_params:
            p.requires_grad = False
        for p in adapter.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=lr)
        model.train()
        for _ in range(max(0, int(steps))):
            opt.zero_grad(set_to_none=True)
            for p in train_probes:
                out = model(p["input_ids"], labels=p["labels"],
                            state_vec=p.get("state_vec"), route_hint=p.get("route_hint"))
                loss = out["loss"]
                loss.backward()
            opt.step()
        opt.zero_grad(set_to_none=True)
        after_val = self._eval_loss(val_probes, eval_fn=eval_fn)
        probe_regression = 0.0
        if baseline_probe_losses is not None:
            after_probe = self._probe_losses(val_probes)
            probe_regression = max((a - b for a, b in zip(after_probe, baseline_probe_losses)),
                                   default=0.0)
        improved = after_val <= baseline_val - min_delta
        no_regression = probe_regression <= max_regression
        accepted = bool(improved and no_regression)
        if not accepted:
            _load_state(adapter, adapter_snapshot)
        # restore requires_grad flags
        for (_, p), flag in zip(base_params, base_requires):
            p.requires_grad = flag
        for p, flag in zip(adapter.parameters(), adapter_requires):
            p.requires_grad = flag
        model.eval()
        base_digest_after = _digest(model, exclude_prefix="state_adapter.")
        base_unchanged = base_digest_before == base_digest_after
        adapter_changed = _digest(adapter) != adapter_digest_before
        if accepted:
            self.versions["adapter"] += 1
            version = self.versions["adapter"]
        else:
            version = self.versions["adapter"]
        out = {
            "accepted": accepted, "version": version,
            "baseline_val_loss": round(baseline_val, 6),
            "after_val_loss": round(after_val, 6),
            "delta": round(after_val - baseline_val, 6),
            "probe_max_regression": round(probe_regression, 6),
            "min_delta": min_delta, "max_regression": max_regression,
            "base_unchanged": base_unchanged, "adapter_changed": adapter_changed,
            "steps": steps, "lr": lr,
        }
        self.audit.append("adapter_update", {"scope": self.scope, **out}, ts=iso(now))
        return out

    # -- expert promotion gate ---------------------------------------------

    def validate_expert_candidate(self, candidate_id: int, val_probes: list[dict[str, Any]], *,
                                  min_delta: float = 1e-3,
                                  max_regression: float = 1e-3,
                                  eval_fn: EvalFn | None = None,
                                  now: str | None = None) -> dict[str, Any]:
        """Promote an inert candidate only if validation improves; else rollback."""
        if self.model is None:
            raise ValueError("model is required")
        if not val_probes:
            raise ValueError("val_probes must be non-empty")
        model = self.model
        sp = model.blocks[0].sparse
        if not (0 <= candidate_id < sp.num_experts):
            raise IndexError(candidate_id)
        if bool(sp.promoted_mask[candidate_id].item()):
            raise ValueError(f"expert {candidate_id} is already promoted")
        base_digest_before = _digest(model)
        baseline_val = self._eval_loss(val_probes, eval_fn=eval_fn)
        baseline_probe_losses = self._probe_losses(val_probes) if eval_fn is None else None
        model.promote_expert_all_layers(candidate_id)
        after_val = self._eval_loss(val_probes, eval_fn=eval_fn)
        probe_regression = 0.0
        if baseline_probe_losses is not None:
            after_probe = self._probe_losses(val_probes)
            probe_regression = max((a - b for a, b in zip(after_probe, baseline_probe_losses)),
                                   default=0.0)
        improved = after_val <= baseline_val - min_delta
        no_regression = probe_regression <= max_regression
        accepted = bool(improved and no_regression)
        if not accepted:
            model.demote_expert_all_layers(candidate_id)
        base_digest_after = _digest(model)
        base_unchanged = base_digest_before == base_digest_after
        if accepted:
            self.versions["expert"] += 1
        out = {
            "candidate_id": candidate_id, "accepted": accepted,
            "version": self.versions["expert"],
            "baseline_val_loss": round(baseline_val, 6),
            "after_val_loss": round(after_val, 6),
            "delta": round(after_val - baseline_val, 6),
            "probe_max_regression": round(probe_regression, 6),
            "min_delta": min_delta, "max_regression": max_regression,
            "base_unchanged": base_unchanged,
            "promoted_after": bool(model.blocks[0].sparse.promoted_mask[candidate_id].item()),
        }
        self.audit.append("expert_promotion", {"scope": self.scope, **out}, ts=iso(now))
        return out
