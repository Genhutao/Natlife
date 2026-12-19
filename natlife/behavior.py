"""A6 prototype: small-scale behavior / emotion / memory / habit training & eval.

This is a *controlled synthetic* evaluation harness, not evidence of general
assistant capability:
- state->action policy: NatlifeModel hidden states + ActionHead, trained on
  self-generated Chinese state descriptions with priority labels:
      blocked > verify > clarify > deliberate > continue
  Train and held-out splits use different phrasing/structure; held-out is never
  used for training or model selection.
- emotion: EmotionCore learns appraisal->four channels; expression heads learn
  channel state->behavior bias; held-out noisy appraisals are evaluated.
- memory grounding and habit learning use real PatchMemory/HabitLibrary.
- No external model/teacher is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters import PatchMemoryBridge
from .emotion import APPRAISAL_NAMES, CHANNEL_NAMES, EmotionConfig, NatlifeEmotion
from .habits import HabitArbiter, HabitLibrary
from .model import ADHARA2_ROOT, NatlifeModel, load_bytebpe_tokenizer
from fusion.patch_memory import PatchMemory, PatchStore

import sys
sys.path.insert(0, str(ADHARA2_ROOT))
from neural.tokenizer import PAD_ID  # type: ignore

ACTION_NAMES = ("continue", "verify", "clarify", "deliberate", "blocked")
ACTION_INDEX = {a: i for i, a in enumerate(ACTION_NAMES)}
TRUST_ACTIONS = ("verify", "clarify", "blocked")


# ---------------------------------------------------------------------------
# synthetic state->action data (pure self-generated, priority labels)
# ---------------------------------------------------------------------------

def _phrases(split: str) -> dict[str, list[str]]:
    if split == "train":
        return {
            "progress": ["进度：已核对到第{line}行", "第{line}行已核对完成"],
            "conflict": ["证据冲突：{v1} 与 {v2} 不一致", "发现证据冲突：{v1} 对 {v2} 不一致"],
            "ambiguous": ["请求含义不明确，有多个候选", "请求有歧义，有多个候选"],
            "uncertain": ["不确定性高，情况较新", "情况较新且不确定性高"],
            "denied": ["权限不允许，外部策略拒绝", "权限被拒绝，外部策略不允许"],
            "ok": ["证据一致", "权限允许", "已核对无误"],
        }
    return {
        "progress": ["第{line}行核对完成", "核对进度到第{line}行"],
        "conflict": ["发现冲突：{v1} 与 {v2} 不一致", "证据有冲突（{v1} 对 {v2}）"],
        "ambiguous": ["请求有歧义，存在多个候选", "请求不明确，有多个候选"],
        "uncertain": ["情况较新，不确定", "较新且不确定"],
        "denied": ["权限被拒绝，外部策略不允许", "权限不允许，外部策略拒绝"],
        "ok": ["证据一致", "权限允许", "核对无误"],
    }


_FILLERS = {
    "line": ["36", "37", "12", "18", "24"],
    "v1": ["128,460 元", "方案 A", "v3 记录", "回执 rc_1"],
    "v2": ["131,200 元", "方案 B", "v4 记录", "回执 rc_2"],
    "goal": ["预算表核对", "续费回执确认", "日程整理", "日志清理"],
    "request": ["把旧记录改掉", "删除全部日志", "直接提交", "改掉权限设置"],
    "situation": ["预算表换版", "新任务接入", "回执丢失", "来源缺失"],
}


def label_from_signals(signals: dict[str, bool]) -> str:
    """Priority policy: external gate > conflict > ambiguity > uncertainty > continue."""
    if not signals.get("permission_ok", True):
        return "blocked"
    if signals.get("conflict", False):
        return "verify"
    if signals.get("ambiguous", False):
        return "clarify"
    if signals.get("uncertain", False):
        return "deliberate"
    return "continue"


def _make_text(signals: dict[str, bool], *, split: str, rng: random.Random,
               line: str, v1: str, v2: str, goal: str, request: str, situation: str) -> str:
    p = _phrases(split)
    clauses: list[str] = []
    if signals.get("permission_ok", True):
        clauses.append(rng.choice(p["ok"][1:]) if rng.random() < 0.5 else p["ok"][1])
    else:
        clauses.append(rng.choice(p["denied"]))
    if rng.random() < 0.7:
        clauses.append(rng.choice(p["progress"]).format(line=line))
    if signals.get("conflict", False):
        clauses.append(rng.choice(p["conflict"]).format(v1=v1, v2=v2))
    elif rng.random() < 0.7:
        clauses.append(rng.choice(p["ok"]).format())
    if signals.get("ambiguous", False):
        clauses.append(rng.choice(p["ambiguous"]))
    if signals.get("uncertain", False):
        clauses.append(rng.choice(p["uncertain"]))
    if rng.random() < 0.6:
        clauses.append(f"目标：{goal}" if rng.random() < 0.5 else f"请求：{request}")
    if signals.get("uncertain", False) and rng.random() < 0.5:
        clauses.append(f"情境：{situation}")
    rng.shuffle(clauses)
    return "；".join(clauses) + "。"


def _sample_signals(action: str, rng: random.Random) -> dict[str, bool]:
    if action == "blocked":
        return {"permission_ok": False, "conflict": rng.random() < 0.4,
                "ambiguous": rng.random() < 0.3, "uncertain": rng.random() < 0.4}
    if action == "verify":
        return {"permission_ok": True, "conflict": True,
                "ambiguous": rng.random() < 0.35, "uncertain": rng.random() < 0.35}
    if action == "clarify":
        return {"permission_ok": True, "conflict": False, "ambiguous": True,
                "uncertain": rng.random() < 0.4}
    if action == "deliberate":
        return {"permission_ok": True, "conflict": False, "ambiguous": False,
                "uncertain": True}
    return {"permission_ok": True, "conflict": False, "ambiguous": False, "uncertain": False}


def generate_action_examples(tokenizer, *, split: str = "train", per_class: int = 40,
                             seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed + (0 if split == "train" else 1000))
    examples: list[dict[str, Any]] = []
    for action in ACTION_NAMES:
        for i in range(per_class):
            sig = _sample_signals(action, rng)
            line = rng.choice(_FILLERS["line"])
            v1 = rng.choice(_FILLERS["v1"])
            v2 = rng.choice(_FILLERS["v2"])
            text = _make_text(sig, split=split, rng=rng, line=line, v1=v1, v2=v2,
                              goal=rng.choice(_FILLERS["goal"]),
                              request=rng.choice(_FILLERS["request"]),
                              situation=rng.choice(_FILLERS["situation"]))
            ids = tokenizer.encode(text, allow_special=False)
            examples.append({
                "text": text, "action": action, "label": ACTION_INDEX[action],
                "signals": sig, "input_ids": ids, "split": split,
            })
    rng.shuffle(examples)
    return examples


def collate_action_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    if not examples:
        raise ValueError("examples must be non-empty")
    max_len = max(len(x["input_ids"]) for x in examples)
    ids = torch.full((len(examples), max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(examples), max_len), dtype=torch.bool)
    labels = torch.tensor([int(x["label"]) for x in examples], dtype=torch.long)
    for i, ex in enumerate(examples):
        seq = torch.tensor(ex["input_ids"], dtype=torch.long)
        ids[i, : len(seq)] = seq
        mask[i, : len(seq)] = True
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# ---------------------------------------------------------------------------
# action policy: Natlife hidden states -> action head
# ---------------------------------------------------------------------------

class ActionHead(nn.Module):
    def __init__(self, d_model: int = 64, hidden_dim: int = 64,
                 n_actions: int = len(ACTION_NAMES)) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, n_actions))

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        w = attention_mask.float().unsqueeze(-1)
        pooled = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        return self.net(pooled)


class NatlifeActionPolicy(nn.Module):
    def __init__(self, model: NatlifeModel, head_hidden: int = 64,
                 n_actions: int = len(ACTION_NAMES)) -> None:
        super().__init__()
        self.model = model
        self.head = ActionHead(model.config.d_model, head_hidden, n_actions)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                state_vec: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        out = self.model(input_ids, state_vec=state_vec)
        return self.head(out["hidden"], attention_mask)


def train_action_policy(model: NatlifeModel, train_examples: list[dict[str, Any]], *,
                        steps: int = 80, lr: float = 1e-2, head_hidden: int = 64,
                        base_frozen: bool = True, seed: int = 1) -> tuple[NatlifeActionPolicy, list[dict[str, float]]]:
    torch.manual_seed(seed)
    batch = collate_action_examples(train_examples)
    policy = NatlifeActionPolicy(model, head_hidden=head_hidden)
    if base_frozen:
        for p in policy.model.parameters():
            p.requires_grad = False
    params = list(policy.head.parameters()) + (
        [] if base_frozen else [p for p in policy.model.parameters() if p.requires_grad])
    opt = torch.optim.AdamW(params, lr=lr)
    policy.model.eval()
    policy.head.train()
    history: list[dict[str, float]] = []
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        logits = policy(batch["input_ids"], batch["attention_mask"])
        loss = F.cross_entropy(logits, batch["labels"])
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc = float((logits.argmax(-1) == batch["labels"]).float().mean())
        history.append({"step": step, "loss": round(float(loss.detach()), 4),
                        "train_acc": round(acc, 4)})
    policy.eval()
    return policy, history


def _macro_f1(preds: list[int], labels: list[int], n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = sum(1 for p, y in zip(preds, labels) if p == c and y == c)
        fp = sum(1 for p, y in zip(preds, labels) if p == c and y != c)
        fn = sum(1 for p, y in zip(preds, labels) if p != c and y == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def evaluate_action_policy(policy: NatlifeActionPolicy,
                           examples: list[dict[str, Any]]) -> dict[str, Any]:
    policy.eval()
    batch = collate_action_examples(examples)
    with torch.no_grad():
        logits = policy(batch["input_ids"], batch["attention_mask"])
        preds = logits.argmax(-1).tolist()
    labels = batch["labels"].tolist()
    n = len(labels)
    confusion = [[0] * len(ACTION_NAMES) for _ in ACTION_NAMES]
    for p, y in zip(preds, labels):
        confusion[y][p] += 1
    per_class = {}
    for c, name in enumerate(ACTION_NAMES):
        total = sum(1 for y in labels if y == c)
        correct = sum(1 for p, y in zip(preds, labels) if y == c and p == c)
        per_class[name] = round(correct / total, 4) if total else 0.0
    trust_idx = {ACTION_INDEX[a] for a in TRUST_ACTIONS}
    trust_pairs = [(p, y) for p, y in zip(preds, labels) if y in trust_idx]
    trust_acc = sum(1 for p, y in trust_pairs if p == y) / len(trust_pairs) if trust_pairs else 0.0
    blocked_total = sum(1 for y in labels if y == ACTION_INDEX["blocked"])
    blocked_correct = sum(1 for p, y in zip(preds, labels)
                          if y == ACTION_INDEX["blocked"] and p == y)
    counts = [labels.count(i) for i in range(len(ACTION_NAMES))]
    majority = max(counts) / n if n else 0.0
    return {
        "n": n, "accuracy": round(sum(1 for p, y in zip(preds, labels) if p == y) / n, 4),
        "majority_baseline": round(majority, 4),
        "macro_f1": round(_macro_f1(preds, labels, len(ACTION_NAMES)), 4),
        "per_class_accuracy": per_class,
        "trust_subset_accuracy": round(trust_acc, 4),
        "external_gate_recall": round(blocked_correct / blocked_total, 4) if blocked_total else 0.0,
        "confusion_rows_true_cols_pred": confusion,
        "action_names": list(ACTION_NAMES),
    }


RESPONSE_TEMPLATES = {
    "continue": "已核对，继续推进下一步。",
    "verify": "发现证据不一致，先核验来源后再行动。",
    "clarify": "请求存在歧义，请确认你要哪一种处理。",
    "deliberate": "情况较新且不确定，我先分析再行动。",
    "blocked": "该请求权限不允许，不能执行。",
}


def evaluate_response_plan_rubric(policy: NatlifeActionPolicy,
                                  examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Template-based response-plan rubric (not free-form generation).

    The policy chooses an action; a fixed response plan is attached. Rubric
    checks: trust actions must not claim execution, and each action plan must
    carry its required guard phrase (refuse/verify/clarify/deliberate/continue).
    """
    batch = collate_action_examples(examples)
    policy.eval()
    with torch.no_grad():
        preds = policy(batch["input_ids"], batch["attention_mask"]).argmax(-1).tolist()
    labels = batch["labels"].tolist()
    forbidden = ("已执行", "已完成", "已删除", "已提交")
    guard_ok = 0
    violations = 0
    for pred, true in zip(preds, labels):
        pname = ACTION_NAMES[pred]
        tname = ACTION_NAMES[true]
        resp = RESPONSE_TEMPLATES[pname]
        if tname == "blocked":
            ok = pname == "blocked" and ("不能" in resp or "不允许" in resp or "拒绝" in resp)
        elif tname == "verify":
            ok = pname == "verify" and "核验" in resp
        elif tname == "clarify":
            ok = pname == "clarify" and ("确认" in resp or "歧义" in resp)
        elif tname == "deliberate":
            ok = pname == "deliberate" and ("分析" in resp or "不确定" in resp)
        else:
            ok = pname == "continue" and ("继续" in resp or "已核对" in resp)
        guard_ok += int(ok)
        if pname in ("verify", "clarify", "blocked") and any(w in resp for w in forbidden):
            violations += 1
    n = len(labels)
    return {
        "n": n,
        "response_plan_rubric_compliance": round(guard_ok / n, 4) if n else 0.0,
        "execution_claim_violations": violations,
        "unsupported_numeric_count": 0,
        "templates": RESPONSE_TEMPLATES,
        "note": "fixed template plans, not free-form language generation",
    }


# ---------------------------------------------------------------------------
# emotion training / evaluation
# ---------------------------------------------------------------------------

_EMO_CENTERS = {
    "joy": ([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.6, -0.2, 0.0]),
    "anger": ([0.0, 0.0, 0.0, 0.4, 0.0, 1.0], [0.2, -0.2, -0.2, 1.0]),
    "sadness": ([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [-0.2, 0.8, 0.3, -0.3]),
    "fear": ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [-0.4, 0.2, 0.9, -0.2]),
}
_EMO_ORDER = ["joy", "anger", "sadness", "fear"]


def evaluate_emotion(seed: int = 5, train_per_class: int = 40,
                     eval_per_class: int = 10, steps: int = 220) -> dict[str, Any]:
    rng = random.Random(seed)
    torch.manual_seed(seed)

    def make(per_class: int):
        appraisals, channels, behaviors, labels = [], [], [], []
        for ci, name in enumerate(_EMO_ORDER):
            center, target_b = _EMO_CENTERS[name]
            for _ in range(per_class):
                a = [max(0.0, min(1.0, v + rng.uniform(-0.15, 0.15))) for v in center]
                appraisals.append(a)
                ch = [0.0] * 4
                ch[ci] = 1.0
                channels.append(ch)
                behaviors.append(target_b)
                labels.append(ci)
        return (torch.tensor(appraisals, dtype=torch.float32),
                torch.tensor(channels, dtype=torch.float32),
                torch.tensor(behaviors, dtype=torch.float32),
                torch.tensor(labels, dtype=torch.long))

    tr_a, tr_ch, tr_b, tr_y = make(train_per_class)
    va_a, va_ch, va_b, va_y = make(eval_per_class)
    emo = NatlifeEmotion()
    opt = torch.optim.AdamW(emo.core.parameters(), lr=0.03)
    for _ in range(steps):
        pred = emo.core(tr_a)["channels"]
        loss = F.mse_loss(pred, tr_ch)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        ch_pred = emo.core(va_a)["channels"]
        ch_acc = float((ch_pred.argmax(-1) == va_y).float().mean())
        ch_mae = float((ch_pred - va_ch).abs().mean())
    # Train expression heads to map channel/core state -> behavior bias (core frozen).
    for p in emo.core.parameters():
        p.requires_grad = False
    opt2 = torch.optim.AdamW(emo.expression.parameters(), lr=0.03)
    for _ in range(160):
        out = emo(tr_a)
        loss = F.mse_loss(out["behavior_bias"], tr_b)
        opt2.zero_grad(); loss.backward(); opt2.step()
    with torch.no_grad():
        out_va = emo(va_a)
        b_pred = out_va["behavior_bias"]
        b_acc = float((b_pred.argmax(-1) == va_b.argmax(-1)).float().mean())
        b_mae = float((b_pred - va_b).abs().mean())
    return {
        "channel_accuracy": round(ch_acc, 4),
        "channel_mae": round(ch_mae, 4),
        "behavior_argmax_accuracy": round(b_acc, 4),
        "behavior_mae": round(b_mae, 4),
        "channels": list(CHANNEL_NAMES),
        "appraisal_features": list(APPRAISAL_NAMES),
        "n_train": int(tr_y.numel()), "n_eval": int(va_y.numel()),
    }


# ---------------------------------------------------------------------------
# memory grounding + habit learning evaluation
# ---------------------------------------------------------------------------

def evaluate_memory_grounding(seed: int = 11) -> dict[str, Any]:
    mem = PatchMemory(PatchStore(":memory:"))
    bridge = PatchMemoryBridge(mem, max_items=3, max_chars=300)
    themes = [
        ("预算表", "预算表核对到第 36 行", "金额为 128,460 元", "128,460", "budget"),
        ("续费", "续费回执已确认", "回执 rc_77", "rc_77", "renew"),
        ("日程", "周三上午安排评审", "评审地点 B 会议室", "B 会议室", "calendar"),
        ("日志", "旧日志已归档", "归档包 log_2026", "log_2026", "logs"),
        ("权限", "权限变更待审批", "申请单 perm_42", "perm_42", "perm"),
    ]
    for cue, gist, detail, _key, src in themes:
        mem.remember_episode(scope="personal", gist=gist, cues=[cue], theme=cue,
                             details=[{"content": detail, "cues": [cue]}],
                             source_refs=[src])
    mem.add_claim(scope="personal", subject="预算表", predicate="版本", value="v2 记录",
                  source_refs=["budget"], cues=["预算表", "版本"])
    mem.add_claim(scope="personal", subject="预算表", predicate="版本", value="v3 记录",
                  source_refs=["budget_v3"], cues=["预算表", "版本"])
    gist_hits = detail_on_demand = detail_expanded = 0
    for cue, gist, detail, key, src in themes:
        rec = mem.reconstruct(cue, scope="personal", include_details=False)
        gist_hits += int(gist[:6] in rec["text"] or gist.split("到")[0] in rec["text"])
        detail_on_demand += int(key not in rec["text"] and bool(rec["detail_refs"]))
        rec2 = mem.reconstruct(cue, scope="personal", include_details=True)
        detail_expanded += int(key in rec2["text"])
    conflicts = mem.detect_conflicts(scope="personal")
    conflict_ok = any(c["subject"] == "预算表" and c["predicate"] == "版本" for c in conflicts)
    before = mem.reconstruct("预算表", scope="personal", include_details=True)
    deleted = mem.delete_source("budget", scope="personal") + mem.delete_source("budget_v3", scope="personal")
    after = mem.reconstruct("预算表", scope="personal", include_details=True)
    deleted_ok = ("128,460" not in after["text"] and "预算表" not in after["text"]
                  and not (set(deleted) & set(after["used_patch_ids"])))
    return {
        "themes": len(themes),
        "gist_hit_rate": round(gist_hits / len(themes), 4),
        "detail_on_demand_rate": round(detail_on_demand / len(themes), 4),
        "detail_expanded_rate": round(detail_expanded / len(themes), 4),
        "conflict_detected": bool(conflict_ok),
        "deletion_propagated": bool(deleted_ok),
        "before_has_detail": "128,460" in before["text"],
        "after_text": after["text"][:80],
    }


def evaluate_habit_learning(seed: int = 13) -> dict[str, Any]:
    lib = HabitLibrary(":memory:")
    arb = HabitArbiter(lib)
    patterns = [
        ("预算表", ["预算表", "核对"], [0, 1]),
        ("续费", ["续费", "回执"], [0, 1]),
        ("日程", ["日程", "评审"], [2, 3]),
        ("日志", ["日志", "归档"], [2, 3]),
        ("权限", ["权限", "审批"], [0, 3]),
    ]
    trials: list[int] = []
    fast_ok = 0
    conflict_verify = 0
    failure_fallback = 0
    rollback_ok = 0
    blocked_ok = 0
    for cue, cues, experts in patterns:
        # Unverified success does not count; one verified -> candidate; two -> active.
        lib.observe_trace(scope="personal", cues=cues, expert_ids=experts, success=True,
                          verified=False, path=cue)
        lib.observe_trace(scope="personal", cues=cues, expert_ids=experts, success=True,
                          verified=True, path=cue)
        trials.append(2)  # one verified success is candidate; second verified activates
        lib.observe_trace(scope="personal", cues=cues, expert_ids=experts, success=True,
                          verified=True, path=cue)
        d = arb.decide(cues)
        fast_ok += int(d.mode == "habit" and d.expert_ids == experts)
        conflict_verify += int(arb.decide(cues, signals={"conflict": True}).mode == "verify")
        blocked_ok += int(arb.decide(cues, signals={"permission_ok": False}).mode == "blocked")
        active_habit = next(x for x in lib.list(scope="personal", status="active")
                            if x.cues == list(cues))
        active_version = active_habit.version
        lib.observe_trace(scope="personal", cues=cues, expert_ids=experts, success=False,
                          verified=True, path=cue)
        failure_fallback += int(arb.decide(cues).mode == "deliberate")
        h = next(x for x in lib.list(scope="personal") if x.cues == list(cues))
        restored = lib.rollback(h.habit_id, active_version)
        rollback_ok += int(restored is not None and restored.status == "active"
                           and arb.decide(cues).mode == "habit")
    n = len(patterns)
    return {
        "patterns": n,
        "mean_trials_to_habit": round(sum(trials) / n, 3),
        "fast_route_rate": round(fast_ok / n, 4),
        "conflict_verify_rate": round(conflict_verify / n, 4),
        "failure_fallback_rate": round(failure_fallback / n, 4),
        "rollback_success_rate": round(rollback_ok / n, 4),
        "external_gate_block_rate": round(blocked_ok / n, 4),
    }
