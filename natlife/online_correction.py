"""Session-scoped error-driven updates to the classifier. No transcript or generated answer is stored."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .dialogue_state import SIGNALS, N

# The UI asks what the user intended, not which answer to return.
OPTIONS = {
    "lonely": "想有人陪",
    "sad": "难过",
    "angry": "生气",
    "anxious": "紧张",
    "happy": "分享喜悦",
    "relieved": "松了口气",
    "listen": "只希望被倾听",
    "advice": "想听建议",
    "silence": "想静一静",
    "deny": "否认刚才的判断",
    "reason": "询问理由",
    "repeat": "追问上一题",
    "affection": "询问感情",
    "understand": "确认是否理解",
    "binary": "只想听简答",
    "surprise": "惊讶",
    "role_keep": "继续扮演",
    "role_exit": "退出角色",
    "identity": "问身份",
    "companion": "邀请陪伴",
    "greet": "打招呼",
    "other": "一般闲聊",
    "task_start": "继续任务",
    "task_fail": "反馈失败",
    "task_done": "反馈完成",
    "imagine": "一起想象",
    "topic": "切换话题",
    "correct": "指出答错了",
    "self_feel": "询问模型感受",
    "see": "问感知能力",
    "role_talk": "剧情互动",
}


@dataclass(frozen=True)
class Adaptation:
    directions: torch.Tensor
    delta: torch.Tensor

    @classmethod
    def empty(cls, encoder):
        key = encoder.pool.weight
        return cls(key.new_zeros(0, encoder.config.d_model * 4), key.new_zeros(0, N))

    @property
    def rank(self):
        return self.directions.shape[0]

    @property
    def parameters(self):
        return self.directions.numel() + self.delta.numel()

    def apply(self, features, base):
        if not self.rank:
            return base
        # Polynomial feature map keeps updates local in the learned representation.
        agreement = (features @ self.directions.T).clamp(0, 1).pow(6)
        return base + agreement @ self.delta

    @torch.no_grad()
    def update(self, key, base, intent, limit=32):
        """Grow one hidden unit with a least-change margin update for the corrected class."""
        if intent not in OPTIONS or limit < 1:
            raise ValueError("unknown supervision or limit")
        if key.shape != (1, self.directions.shape[1]) or base.shape != (1, N):
            raise ValueError("single feedback expected")
        if not torch.isfinite(key).all() or not torch.isfinite(base).all() or key.norm() < 1.0e-6:
            raise ValueError("invalid feedback state")
        key = F.normalize(key, dim=1)
        k = SIGNALS.index(intent)
        target = F.one_hot(torch.tensor([k], device=base.device), N).to(base.dtype)
        # Revisit a nearly identical direction in place and cap per-session capacity.
        keep = (key @ self.directions.T)[0] < 0.998
        prev = Adaptation(self.directions[keep], self.delta[keep])
        logits = prev.apply(key, base)
        others = logits.masked_fill(target.bool(), float("-inf"))
        boost = (others.max() - logits[0, k] + 6.0).clamp_min(0.0)
        if boost == 0:
            return prev
        if prev.rank >= limit:
            start = prev.rank - limit + 1
            prev = Adaptation(prev.directions[start:], prev.delta[start:])
            logits = prev.apply(key, base)
            others = logits.masked_fill(target.bool(), float("-inf"))
            boost = (others.max() - logits[0, k] + 6.0).clamp_min(0.0)
        correction = boost * (target - 1.0 / N)
        candidate = Adaptation(
            torch.cat((prev.directions, key), 0), torch.cat((prev.delta, correction), 0)
        )
        trial = candidate.apply(key, base)
        if not torch.isfinite(trial).all() or int(trial.argmax()) != k:
            raise ValueError("update rejected")
        return candidate
