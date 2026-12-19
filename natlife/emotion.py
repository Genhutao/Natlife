"""Natlife AI-native emotion core: one shared core + four channels/expression heads.

Design boundaries (see EMOTION_CORE_DESIGN.md):
- one shared emotion core (not four independent experts);
- four channels: joy / anger / sadness / fear, plus optional valence/arousal;
- expression heads read the core + channels; behavior bias is a bounded internal
  signal for allowed behavior (not a hormone/neurotransmitter simulation);
- no allostasis/hormone machinery; no content safety/refusal restriction is
  applied (Natlife is a general chat model; safety restrictions out of scope).

This module is an interface prototype; it has not been trained on personal data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

CHANNEL_NAMES = ("joy", "anger", "sadness", "fear")
APPRAISAL_NAMES = (
    "goal_progress", "certainty", "social_warmth", "threat", "loss", "unfairness",
)
BEHAVIOR_NAMES = ("approach", "repair", "withdraw", "assert")


@dataclass(frozen=True)
class EmotionConfig:
    appraisal_dim: int = len(APPRAISAL_NAMES)
    core_dim: int = 10
    n_channels: int = len(CHANNEL_NAMES)
    expression_dim: int = 4
    behavior_dim: int = len(BEHAVIOR_NAMES)
    tone_dim: int = 2
    decay: float = 0.6
    hidden_dim: int = 32

    @property
    def state_dim(self) -> int:
        return self.core_dim + self.n_channels + 2


class EmotionCore(nn.Module):
    """One shared core maps appraisal -> core state -> four channels/valence/arousal.

    The core is trained/learned; channels are readouts, not independent experts.
    Dynamics: optional previous state is exponentially blended with the new
    target (inertia), no hormone/allostasis variables.
    """

    def __init__(self, config: EmotionConfig | None = None) -> None:
        super().__init__()
        self.config = config or EmotionConfig()
        c = self.config
        self.appraisal_proj = nn.Sequential(
            nn.Linear(c.appraisal_dim, c.hidden_dim), nn.SiLU(),
            nn.Linear(c.hidden_dim, c.core_dim), nn.Tanh(),
        )
        self.core_recurrent = nn.Linear(c.core_dim, c.core_dim)
        self.channel_head = nn.Linear(c.core_dim, c.n_channels)
        self.valence_head = nn.Linear(c.core_dim, 1)
        self.arousal_head = nn.Linear(c.core_dim, 1)

    def initial_state(self, batch_size: int, device: torch.device | None = None) -> dict[str, torch.Tensor]:
        c = self.config
        dev = device or self.appraisal_proj[0].weight.device
        zeros = torch.zeros(batch_size, c.core_dim, device=dev)
        return {
            "core": zeros,
            "channels": torch.zeros(batch_size, c.n_channels, device=dev),
            "valence": torch.zeros(batch_size, device=dev),
            "arousal": torch.zeros(batch_size, device=dev),
        }

    def forward(self, appraisal: torch.Tensor, *, prev: dict[str, torch.Tensor] | None = None,
                decay: float | None = None) -> dict[str, Any]:
        if appraisal.ndim == 1:
            appraisal = appraisal.unsqueeze(0)
        if appraisal.shape[-1] != self.config.appraisal_dim:
            raise ValueError(f"expected appraisal dim {self.config.appraisal_dim}, got {appraisal.shape[-1]}")
        c = self.config
        d = c.decay if decay is None else float(decay)
        core_target = self.appraisal_proj(appraisal)
        if prev is not None:
            core_target = core_target + 0.25 * torch.tanh(self.core_recurrent(prev["core"]))
        channels_target = torch.sigmoid(self.channel_head(core_target))
        valence_target = torch.tanh(self.valence_head(core_target)).squeeze(-1)
        arousal_target = torch.sigmoid(self.arousal_head(core_target)).squeeze(-1)
        if prev is None:
            core, channels, valence, arousal = core_target, channels_target, valence_target, arousal_target
        else:
            core = d * prev["core"] + (1.0 - d) * core_target
            channels = d * prev["channels"] + (1.0 - d) * channels_target
            valence = d * prev["valence"] + (1.0 - d) * valence_target
            arousal = d * prev["arousal"] + (1.0 - d) * arousal_target
        state_vec = torch.cat([core, channels, valence.unsqueeze(-1), arousal.unsqueeze(-1)], dim=-1)
        return {
            "core": core, "channels": channels, "valence": valence, "arousal": arousal,
            "state_vec": state_vec, "channel_names": CHANNEL_NAMES,
        }


class EmotionExpressionHeads(nn.Module):
    """Four channel expression heads + bounded behavior bias/tone readouts."""

    def __init__(self, config: EmotionConfig | None = None) -> None:
        super().__init__()
        self.config = config or EmotionConfig()
        c = self.config
        self.channel_heads = nn.ModuleList([
            nn.Linear(c.core_dim + 1, c.expression_dim) for _ in range(c.n_channels)
        ])
        self.behavior_head = nn.Linear(c.core_dim + c.n_channels + 2, c.behavior_dim)
        self.tone_head = nn.Linear(c.core_dim + c.n_channels + 2, c.tone_dim)

    def forward(self, emotion: dict[str, Any]) -> dict[str, Any]:
        core = emotion["core"]
        channels = emotion["channels"]
        valence = emotion["valence"].unsqueeze(-1)
        arousal = emotion["arousal"].unsqueeze(-1)
        expressions = []
        for i, head in enumerate(self.channel_heads):
            ch = channels[:, i:i + 1]
            expressions.append(torch.tanh(head(torch.cat([core, ch], dim=-1))))
        expressions_t = torch.stack(expressions, dim=1)  # [B, 4, expr_dim]
        combined = torch.cat([core, channels, valence, arousal], dim=-1)
        behavior_bias = torch.tanh(self.behavior_head(combined))  # [B, behavior_dim]
        tone = torch.tanh(self.tone_head(combined))              # [B, tone_dim]
        return {
            "expressions": expressions_t, "behavior_bias": behavior_bias,
            "tone": tone, "channel_names": CHANNEL_NAMES,
            "behavior_names": BEHAVIOR_NAMES,
        }


class NatlifeEmotion(nn.Module):
    """Convenience wrapper: core + expression heads; state_vec feeds StateAdapter."""

    def __init__(self, config: EmotionConfig | None = None) -> None:
        super().__init__()
        self.config = config or EmotionConfig()
        self.core = EmotionCore(self.config)
        self.expression = EmotionExpressionHeads(self.config)

    @property
    def state_dim(self) -> int:
        return self.config.state_dim

    def forward(self, appraisal: torch.Tensor, *, prev: dict[str, torch.Tensor] | None = None,
                decay: float | None = None) -> dict[str, Any]:
        emo = self.core(appraisal, prev=prev, decay=decay)
        expr = self.expression(emo)
        return {**emo, **expr}
