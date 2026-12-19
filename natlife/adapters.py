"""Natlife N1b adapters: personal state modulation and patch-memory bridge.

- StateAdapter: zero-initialized AdaLN-style modulation of each block; at birth
  it is an exact no-op (state does not disturb the base model), and it can be
  trained/adapted to let personal state, emotion state, and memory summaries
  condition behavior.
- PatchMemoryBridge: reads the general patch memory (gist-first, detail on
  demand) and produces a bounded packet + deterministic feature vector. It does
  not create a second working-memory store; the ActivationView/Reconstruction
  from fusion.patch_memory remains the source of truth.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Iterable

import torch
import torch.nn as nn

from fusion.patch_memory import PatchMemory


class StateAdapter(nn.Module):
    """Per-layer (gamma, beta) modulation from a compact personal-state vector."""

    def __init__(self, *, state_dim: int = 24, d_model: int = 64, n_layers: int = 2,
                 hidden_dim: int = 64) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.net = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, self.n_layers * 2 * self.d_model),
        )
        # Birth-safe: zero modulation at initialization.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state_vec: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        if state_vec.ndim == 1:
            state_vec = state_vec.unsqueeze(0)
        if state_vec.shape[-1] != self.state_dim:
            raise ValueError(f"expected state_dim {self.state_dim}, got {state_vec.shape[-1]}")
        out = self.net(state_vec).view(state_vec.shape[0], self.n_layers, 2, self.d_model)
        return [(out[:, i, 0, :], out[:, i, 1, :]) for i in range(self.n_layers)]

    def zero_modulations(self, batch_size: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
        z = torch.zeros(batch_size, self.d_model, device=device)
        return [(z, z) for _ in range(self.n_layers)]


class PatchMemoryBridge:
    """Bounded gist-first view of patch memory for model state conditioning."""

    def __init__(self, memory: PatchMemory, *, max_items: int = 3,
                 max_chars: int = 400, feature_dim: int = 8,
                 safety_gate: Any | None = None) -> None:
        if feature_dim < 1:
            raise ValueError("feature_dim must be >= 1")
        self.memory = memory
        self.max_items = max(1, int(max_items))
        self.max_chars = max(32, int(max_chars))
        self.feature_dim = int(feature_dim)
        self.safety_gate = safety_gate

    def build_packet(self, cues: Iterable[str] | str, *, scope: str = "personal",
                     goal: str = "", include_details: bool = False,
                     now: str | None = None) -> dict[str, Any]:
        cue_list = [cues] if isinstance(cues, str) else [str(c) for c in cues]
        query = " ".join(cue_list + ([goal] if goal else []))
        rec = self.memory.reconstruct(query, scope=scope, include_details=include_details,
                                      max_patches=self.max_items, now=now)
        items = list(rec["items"])
        gist_items = [x for x in items if x["type"] != "detail"]
        detail_items = [x for x in items if x["type"] == "detail"]
        selected = items[: self.max_items * (3 if include_details else 1)]
        texts: list[str] = []
        chars = 0
        truncated = False
        for item in selected:
            text = str(item.get("text", ""))
            if not text:
                continue
            if chars + len(text) > self.max_chars:
                truncated = True
                remaining = self.max_chars - chars
                if remaining > 8:
                    texts.append(text[:remaining])
                break
            texts.append(text)
            chars += len(text)
        evidence_text = "；".join(texts)
        source_refs: list[str] = []
        for item in selected:
            for src in item.get("source_refs", []):
                if src not in source_refs:
                    source_refs.append(src)
        confidence_vals = [float(x.get("confidence", 0.0)) for x in selected]
        packet = {
            "query": query, "cues": cue_list, "goal": goal, "scope": scope,
            "gist": [x["text"] for x in gist_items][: self.max_items],
            "details": [x["text"] for x in detail_items][: self.max_items],
            "evidence_text": evidence_text,
            "items": selected,
            "patch_ids": list(rec["used_patch_ids"]),
            "detail_refs": list(rec["detail_refs"]),
            "source_refs": source_refs,
            "conflicts": list(rec["conflicts"]),
            "gaps": list(rec["gaps"]),
            "confidence_mean": round(sum(confidence_vals) / len(confidence_vals), 4) if confidence_vals else 0.0,
            "truncated": truncated,
            "include_details": bool(include_details),
            "feature_dim": self.feature_dim,
        }
        if self.safety_gate is not None:
            packet = self.safety_gate.filter_memory_packet(packet)
        return packet

    def feature_vector(self, packet: dict[str, Any], dim: int | None = None) -> torch.Tensor:
        """Deterministic bounded feature vector from a memory packet.

        Hash-based text features + explicit flags (evidence/conflict/gap/source/
        item/detail/confidence/truncation). Not a learned semantic encoder; it
        is a reproducible state summary for the adapter prototype.
        """
        d = self.feature_dim if dim is None else int(dim)
        if d < 1:
            raise ValueError("dim must be >= 1")
        vec = [0.0] * d
        text = str(packet.get("evidence_text", ""))
        grams = [text[i:i + 2] for i in range(max(0, len(text) - 1))] or list(text)
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "big")
            idx = val % d
            sign = 1.0 if (val >> 63) & 1 else -1.0
            vec[idx] += sign * 0.5
        if grams:
            norm = math.sqrt(len(grams))
            vec = [v / norm for v in vec]
        flags = [
            min(1.0, len(packet.get("gist", [])) / 3.0),
            min(1.0, len(packet.get("conflicts", [])) / 3.0),
            min(1.0, len(packet.get("gaps", [])) / 3.0),
            min(1.0, len(packet.get("source_refs", [])) / 5.0),
            min(1.0, len(packet.get("items", [])) / 5.0),
            min(1.0, len(packet.get("detail_refs", [])) / 5.0),
            float(packet.get("confidence_mean", 0.0)),
            1.0 if packet.get("truncated") else 0.0,
        ]
        for i in range(min(8, d)):
            vec[i] += 0.5 * flags[i]
        return torch.tensor(vec, dtype=torch.float32)


def compose_state_vector(emotion_state: dict[str, Any] | torch.Tensor | None,
                         packet: dict[str, Any] | None, bridge: PatchMemoryBridge | None, *,
                         state_dim: int = 24) -> torch.Tensor:
    """Compose emotion state + patch-memory features into [B, state_dim]."""
    batch = 1
    emo: torch.Tensor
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
    combined = torch.cat([emo.float(), mem.float()], dim=-1)
    if combined.shape[-1] >= state_dim:
        return combined[:, :state_dim]
    pad = torch.zeros(batch, state_dim - combined.shape[-1], dtype=combined.dtype)
    return torch.cat([combined, pad], dim=-1)
