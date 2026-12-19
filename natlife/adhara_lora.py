"""Minimal custom LoRA for Adhara2 (pure PyTorch, no PEFT).

Used for initial capability/context distillation into the self-developed
Adhara2 0.3B base. Base weights are frozen; only low-rank A/B matrices train.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

TARGET_SUFFIXES = (
    "attn.qkv_proj", "attn.o_proj", "ffn.w1", "ffn.w2", "ffn.w3",
    "memory.q_proj", "memory.k_proj", "memory.v_proj", "memory.o_proj", "memory.gate_proj",
    "affect_mod",
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        self.A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def attach_lora(model: nn.Module, *, r: int = 8, alpha: float = 16.0) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    for name, mod in list(model.named_modules()):
        if name.startswith("blocks.") and any(name.endswith(s) for s in TARGET_SUFFIXES):
            parent = model.get_submodule(name.rpartition(".")[0])
            setattr(parent, name.rpartition(".")[2], LoRALinear(mod, r=r, alpha=alpha))
    return [p for p in model.parameters() if p.requires_grad]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters()
            if p.requires_grad}


def save_lora(model: nn.Module, path: str | Path, *, r: int, alpha: float,
              meta: dict[str, Any] | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"r": int(r), "alpha": float(alpha), "state_dict": lora_state_dict(model),
                "meta": meta or {}}, path)


def load_lora(model: nn.Module, path: str | Path) -> dict[str, Any]:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    r, alpha = int(blob["r"]), float(blob["alpha"])
    attach_lora(model, r=r, alpha=alpha)
    missing, unexpected = model.load_state_dict(blob["state_dict"], strict=False)
    # Base weights are not in the adapter; only LoRA keys should be loaded.
    loaded = set(blob["state_dict"]) - set(unexpected)
    return {"r": r, "alpha": alpha, "loaded": len(loaded), "missing": list(missing),
            "unexpected": list(unexpected), "meta": blob.get("meta", {})}


@torch.no_grad()
def fold_for_inference(model: nn.Module) -> int:
    """Fold attached LoRA into a disposable in-memory model for inference."""
    count = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            mod.base.weight.addmm_(mod.B, mod.A, alpha=mod.scale)
            parent, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent), attr, mod.base)
            count += 1
    return count
