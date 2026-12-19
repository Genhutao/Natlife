"""Round-5 probe: small-scale behavior/emotion/memory/habit training & held-out eval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .behavior import (
    evaluate_action_policy, evaluate_emotion, evaluate_habit_learning,
    evaluate_memory_grounding, evaluate_response_plan_rubric,
    generate_action_examples, train_action_policy,
)
from .model import NatlifeConfig, NatlifeModel, load_bytebpe_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def _rss_gb() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e9, 3)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "behavior_probe.json")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok = load_bytebpe_tokenizer()

    train_ex = generate_action_examples(tok, split="train", per_class=40, seed=args.seed)
    eval_ex = generate_action_examples(tok, split="eval", per_class=10, seed=args.seed)
    model = NatlifeModel(NatlifeConfig(
        vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=128, local_window_size=64, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=96, shared_hidden=64,
        state_dim=24, router_mode="flat",
    ))
    t = time.perf_counter()
    policy, history = train_action_policy(model, train_ex, steps=80, lr=1e-2,
                                          head_hidden=64, base_frozen=True, seed=args.seed)
    train_sec = time.perf_counter() - t
    t = time.perf_counter()
    action_eval = evaluate_action_policy(policy, eval_ex)
    eval_ms = (time.perf_counter() - t) * 1000
    rubric_eval = evaluate_response_plan_rubric(policy, eval_ex)

    t = time.perf_counter()
    emotion_eval = evaluate_emotion(seed=args.seed)
    emotion_sec = time.perf_counter() - t
    memory_eval = evaluate_memory_grounding(seed=args.seed)
    habit_eval = evaluate_habit_learning(seed=args.seed)

    head_params = sum(p.numel() for p in policy.head.parameters())
    result = {
        "probe": "Natlife Round 5 A6 small-scale behavior/emotion/memory/habit evaluation",
        "data": {
            "train": len(train_ex), "eval": len(eval_ex),
            "actions": list(action_eval["action_names"]),
            "generation": "pure self-generated Chinese templates; priority labels verify>clarify>deliberate>continue; train/eval use different phrasing/structure; no safety/refusal restrictions",
        },
        "action_policy": {
            "model": "NatlifeModel tiny (2 layers, d=64, flat sparse experts, base frozen) + ActionHead",
            "head_params": head_params,
            "total_params": model.total_parameter_count(),
            "steps": 80, "train_seconds": round(train_sec, 2),
            "final_train_loss": history[-1]["loss"] if history else None,
            "final_train_acc": history[-1]["train_acc"] if history else None,
            "eval": action_eval,
            "response_plan_rubric": rubric_eval,
            "eval_ms": round(eval_ms, 2),
        },
        "emotion": {"metrics": emotion_eval, "train_seconds": round(emotion_sec, 2)},
        "memory_grounding": memory_eval,
        "habit_learning": habit_eval,
        "rss_gb": _rss_gb(),
        "notes": [
            "controlled synthetic tasks; keyword-rich templates; 100% held-out accuracy would NOT mean general NLU/assistant capability",
            "action policy trains only a small head on frozen Natlife features (no external teacher/base)",
            "emotion core/expression heads trained on synthetic noisy appraisals; memory/habit use real modules",
            "no free-form response generation, persona dialogue or large-scale pretraining claim",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "action_eval": action_eval,
        "response_rubric": {k: rubric_eval[k] for k in (
            "n", "response_plan_rubric_compliance", "execution_claim_violations",
            "unsupported_numeric_count")},
        "train_seconds": round(train_sec, 2),
        "emotion": emotion_eval,
        "memory": memory_eval,
        "habits": habit_eval,
        "rss_gb": result["rss_gb"],
    }, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
