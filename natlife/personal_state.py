"""Personal state bridge: anchor + structured self-model + emotion + patch memory.

Closes the architecture-vision loop at prototype level:
- stable anchor (read-only, versioned) and structured self-model (goal stack,
  capability bounds, preferences, confidence) come from the authoritative
  fusion state/anchor layer (not a second source of truth);
- emotion state and patch-memory features are composed with anchor/self-model
  into a compact state vector for NatlifeModel's zero-initialized StateAdapter;
- a bounded working context is assembled on demand from the current user
  request + evidence gist (+ optional goal title); it is an activation view,
  not an independent working-memory store, and always keeps the user request
  (context can be small, but not zero).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import torch

from fusion.anchor import Anchor
from fusion.state import project_self_model

from .adapters import PatchMemoryBridge
from .emotion import NatlifeEmotion


def _unit_hash(text: str) -> float:
    digest = hashlib.blake2b(str(text).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(2 ** 64 - 1)


def anchor_features(anchor: Anchor | None, dim: int = 4) -> torch.Tensor:
    """Stable features from the read-only anchor (digest/version/caps/conventions)."""
    vec = [0.0] * dim
    if anchor is not None:
        caps = anchor.capability_bounds or {}
        tools = caps.get("tools", []) if isinstance(caps, dict) else []
        raw = [
            _unit_hash(anchor.digest), _unit_hash(anchor.assistant_name + "|" + anchor.tone),
            min(len(caps), 5) / 5.0, min(len(tools), 5) / 5.0,
            min(len(anchor.conventions), 5) / 5.0, _unit_hash(anchor.version),
        ]
        for i in range(dim):
            vec[i] = raw[i % len(raw)]
    return torch.tensor(vec, dtype=torch.float32)


def self_model_features(self_model: dict[str, Any] | None, dim: int = 8,
                        anchor: Anchor | None = None) -> torch.Tensor:
    """Deterministic features: goals, confirmed steps, bounds, prefs, confidence, hashes."""
    sm = self_model or {}
    goals = list(sm.get("goal_stack", []) or [])
    caps = sm.get("capability_bounds", {}) or {}
    tools = caps.get("tools", []) if isinstance(caps, dict) else []
    prefs = list(sm.get("preference_refs", []) or [])
    confs = list(sm.get("confidence", []) or [])
    confirmed = sum(len(g.get("confirmed_steps", []) or []) for g in goals)
    conf_vals: list[float] = []
    for c in confs:
        if c.get("p_cal") is not None:
            conf_vals.append(float(c["p_cal"]))
        else:
            conf_vals.append({"supported": 1.0, "unknown": 0.5, "conflicting": 0.0}.get(
                str(c.get("evidence_status", "unknown")), 0.5))
    conf_mean = sum(conf_vals) / len(conf_vals) if conf_vals else 0.0
    raw = [
        min(len(goals), 3) / 3.0,
        min(confirmed, 5) / 5.0,
        min(len(caps), 5) / 5.0,
        min(len(tools), 5) / 5.0,
        min(len(prefs), 5) / 5.0,
        max(0.0, min(1.0, conf_mean)),
        _unit_hash(anchor.digest) if anchor is not None else 0.0,
        _unit_hash(json.dumps(sm, ensure_ascii=False, sort_keys=True, default=str)),
    ]
    if anchor is not None and sm.get("anchor_ref"):
        raw[6] = _unit_hash(json.dumps(sm["anchor_ref"], ensure_ascii=False, sort_keys=True))
    vec = [0.0] * dim
    for i in range(dim):
        vec[i] = raw[i % len(raw)]
    return torch.tensor(vec, dtype=torch.float32)


@dataclass(frozen=True)
class PersonalStateConfig:
    state_dim: int = 32
    self_model_dim: int = 8
    memory_dim: int = 8
    max_context_tokens: int = 128


def compose_personal_state(emotion_state: dict[str, Any] | torch.Tensor | None = None,
                           packet: dict[str, Any] | None = None,
                           bridge: PatchMemoryBridge | None = None,
                           self_model: dict[str, Any] | None = None,
                           *, anchor: Anchor | None = None,
                           state_dim: int = 32,
                           self_model_dim: int = 8) -> torch.Tensor:
    """Compose emotion + memory + self-model/anchor features into [B, state_dim]."""
    batch = 1
    if isinstance(emotion_state, dict):
        emo = emotion_state["state_vec"]
        if emo.ndim == 1:
            emo = emo.unsqueeze(0)
        batch = emo.shape[0]
    elif isinstance(emotion_state, torch.Tensor):
        emo = emotion_state.unsqueeze(0) if emotion_state.ndim == 1 else emotion_state
        batch = emo.shape[0]
    else:
        emo = torch.zeros(1, 16)
    mem_dim = bridge.feature_dim if bridge is not None else 8
    if packet is not None and bridge is not None:
        mem = bridge.feature_vector(packet, dim=mem_dim).unsqueeze(0).expand(batch, -1)
    else:
        mem = torch.zeros(batch, mem_dim)
    sm = self_model_features(self_model, dim=self_model_dim, anchor=anchor).unsqueeze(0).expand(batch, -1)
    combined = torch.cat([emo.float(), mem.float(), sm.float()], dim=-1)
    if combined.shape[-1] >= state_dim:
        return combined[:, :state_dim]
    pad = torch.zeros(batch, state_dim - combined.shape[-1], dtype=combined.dtype)
    return torch.cat([combined, pad], dim=-1)


class PersonalStateAssembler:
    def __init__(self, *, anchor: Anchor | None = None,
                 emotion: NatlifeEmotion | None = None,
                 bridge: PatchMemoryBridge | None = None,
                 config: PersonalStateConfig | None = None) -> None:
        self.anchor = anchor
        self.emotion = emotion
        self.bridge = bridge
        self.config = config or PersonalStateConfig()

    def build(self, *, self_model: dict[str, Any] | None = None,
              emotion_state: dict[str, Any] | torch.Tensor | None = None,
              appraisal: torch.Tensor | None = None,
              packet: dict[str, Any] | None = None) -> dict[str, Any]:
        if emotion_state is None and appraisal is not None and self.emotion is not None:
            emotion_state = self.emotion(appraisal)
        state_vec = compose_personal_state(
            emotion_state, packet, self.bridge, self_model, anchor=self.anchor,
            state_dim=self.config.state_dim, self_model_dim=self.config.self_model_dim)
        return {
            "state_vec": state_vec,
            "self_model": self_model,
            "emotion": emotion_state if isinstance(emotion_state, dict) else None,
            "packet": packet,
            "anchor_version": self.anchor.version if self.anchor is not None else None,
            "anchor_digest": self.anchor.digest if self.anchor is not None else None,
            "state_dim": self.config.state_dim,
        }

    def build_context(self, user_text: str, tokenizer: Any, *,
                      packet: dict[str, Any] | None = None,
                      self_model: dict[str, Any] | None = None,
                      max_tokens: int | None = None,
                      include_evidence: bool = True) -> dict[str, Any]:
        """Bounded on-demand working context; user request is always retained."""
        budget = self.config.max_context_tokens if max_tokens is None else int(max_tokens)
        if budget < 1:
            raise ValueError("max_tokens must be >= 1")
        user_ids = list(tokenizer.encode(user_text, allow_special=False)) or [0]
        truncated = False
        evidence_included = goal_included = False
        if len(user_ids) >= budget:
            ids = user_ids[:budget]
            truncated = len(user_ids) > budget
        else:
            remaining = budget - len(user_ids)
            prefix: list[int] = []
            evidence_text = str((packet or {}).get("evidence_text", "")) if include_evidence else ""
            if evidence_text:
                ev_ids = list(tokenizer.encode("记忆：" + evidence_text, allow_special=False))
                take = ev_ids[:remaining]
                prefix += take
                evidence_included = len(take) > 0
                truncated = truncated or len(take) < len(ev_ids)
                remaining -= len(take)
            goals = list((self_model or {}).get("goal_stack", []) or [])
            if remaining > 0 and goals:
                title = str(goals[0].get("title", ""))
                if title:
                    g_ids = list(tokenizer.encode("目标：" + title, allow_special=False))
                    take = g_ids[:remaining]
                    prefix += take
                    goal_included = len(take) > 0
                    truncated = truncated or len(take) < len(g_ids)
                    remaining -= len(take)
            ids = prefix + user_ids
            truncated = truncated or len(ids) > budget
            ids = ids[:budget]
        text = tokenizer.decode(ids)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "token_count": len(ids), "max_tokens": budget, "text": text,
            "user_text": user_text, "evidence_included": evidence_included,
            "goal_included": goal_included, "truncated": truncated,
        }


def build_self_model(world_state: Any, anchor: Anchor, task: Any | None = None,
                     *, now: str | None = None) -> dict[str, Any]:
    """Read-only projection from authoritative WorldState + Anchor."""
    return project_self_model(world_state, anchor, task, now=now)
