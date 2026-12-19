"""N1 probe: Natlife model wired to Adhara2 ByteBPE attention/tokenizer."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .model import NatlifeConfig, NatlifeModel, load_bytebpe_tokenizer
from .model import ADHARA2_ROOT  # noqa: F401  (ensures Adhara2 path is available)

import sys
sys.path.insert(0, str(ADHARA2_ROOT))
from neural.tokenizer import EOS_ID, PAD_ID  # type: ignore

ROOT = Path(__file__).resolve().parents[1]


def _examples(tok) -> tuple[torch.Tensor, torch.Tensor]:
    pairs = [
        ("已核对到第 36 行，下一步做什么？", "从第 37 行继续核对。"),
        ("结果未知怎么办？", "先查询回执，不重复提交。"),
        ("预算表换版了怎么办？", "先按稳定记录 ID 对齐版本。"),
    ]
    seqs, labels = [], []
    for user, answer in pairs:
        prompt_ids = tok.encode_chat_turn(user, ai_text=None, add_bos=True, add_eos=False)
        ans_ids = tok.encode(answer, allow_special=False) + [EOS_ID]
        ids = prompt_ids + ans_ids
        lab = [-100] * len(prompt_ids) + ans_ids
        seqs.append(ids)
        labels.append(lab)
    max_len = max(len(x) for x in seqs)
    input_ids = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    label_t = torch.full((len(seqs), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(seqs, labels)):
        input_ids[i, :len(x)] = torch.tensor(x)
        label_t[i, :len(y)] = torch.tensor(y)
    return input_ids, label_t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "model_probe.json")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    tok = load_bytebpe_tokenizer()
    cfg = NatlifeConfig(
        vocab_size=tok.vocab_size, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=128, local_window_size=64, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=96, shared_hidden=64,
    )
    model = NatlifeModel(cfg)
    input_ids, labels = _examples(tok)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    step_records = []
    for step in range(3):
        t = time.perf_counter()
        out = model(input_ids, labels=labels)
        fwd = time.perf_counter() - t
        t = time.perf_counter()
        loss = out["loss"] + model.config.top_k * 0.0 + 0.01 * out["aux_loss"]
        loss.backward()
        bwd = time.perf_counter() - t
        opt.step(); opt.zero_grad(set_to_none=True)
        step_records.append({
            "step": step, "loss": round(float(loss.detach()), 4),
            "forward_ms": round(fwd * 1000, 2), "backward_ms": round(bwd * 1000, 2),
        })

    model.eval()
    growth = []
    with torch.no_grad():
        prev_logits = model(input_ids)["logits"]
    for target in (4, 8, 16):
        before = None
        if model.blocks[0].sparse.num_experts < target:
            with torch.no_grad():
                before = model(input_ids)["logits"]
            while model.blocks[0].sparse.num_experts < target:
                model.add_expert_all_layers()
            with torch.no_grad():
                after = model(input_ids)["logits"]
            birth = float((after - before).abs().max().item())
        else:
            birth = None
        with torch.no_grad():
            out = model(input_ids)
        growth.append({
            "experts_total": model.blocks[0].sparse.num_experts,
            "experts_promoted": model.blocks[0].sparse.num_promoted,
            "total_params": model.total_parameter_count(),
            "active_expert_params": model.active_expert_parameter_count(),
            "active_params_router": model.active_parameter_count("router"),
            "active_params_habit": model.active_parameter_count("habit"),
            "active_ratio_router": round(model.active_parameter_count("router") / model.total_parameter_count(), 4),
            "birth_logits_max_abs_change": birth,
            "loss": round(float(out["loss"].detach()), 4) if out["loss"] is not None else None,
        })

    params_at_16 = {
        "total": model.total_parameter_count(),
        "mandatory_core": model._core_parameter_count(),
        "active_expert": model.active_expert_parameter_count(),
        "active_total_router": model.active_parameter_count("router"),
        "active_total_habit": model.active_parameter_count("habit"),
    }
    # Promotion / rollback on the multi-token batch.
    with torch.no_grad():
        base_logits = model(input_ids)["logits"]
    candidate = model.add_expert_all_layers()
    with torch.no_grad():
        inert_logits = model(input_ids)["logits"]
    model.promote_expert_all_layers(candidate)
    with torch.no_grad():
        promoted_logits = model(input_ids)["logits"]
    model.demote_expert_all_layers(candidate)
    with torch.no_grad():
        rollback_logits = model(input_ids)["logits"]
    promotion = {
        "expert_id": candidate,
        "inert_vs_base_max_abs": float((inert_logits - base_logits).abs().max().item()),
        "promoted_vs_base_max_abs": float((promoted_logits - base_logits).abs().max().item()),
        "rollback_vs_base_max_abs": float((rollback_logits - base_logits).abs().max().item()),
        "note": "inert birth is zero-change; promotion may alter top-k routing and must be validated/rolled back",
    }

    # Habit-route cache on a single-token cue (cached top-k equals per-token top-k).
    single = torch.tensor([[tok.encode("继续", allow_special=False)[0]]])
    with torch.no_grad():
        first = model(single, route_cue="继续预算核对")
    with torch.no_grad():
        second = model(single, route_cue="继续预算核对")
    habit = {
        "first_sources": [r["source"] for r in first["route_info"]],
        "second_sources": [r["source"] for r in second["route_info"]],
        "second_router_rows_read": [r["router_rows_read"] for r in second["route_info"]],
        "logits_max_abs_diff": float((first["logits"] - second["logits"]).abs().max().item()),
        "cache_stats": model.route_cache_stats(),
    }

    result = {
        "probe": "Natlife N1 model wiring (Adhara2 ByteBPE + attention/RMSNorm + Natlife sparse FFN)",
        "config": {k: getattr(cfg, k) for k in (
            "vocab_size", "d_model", "n_heads", "n_kv_heads", "n_layers", "top_k",
            "initial_experts", "expert_hidden", "shared_hidden")},
        "tokenizer": {"class": tok.__class__.__name__, "vocab_size": tok.vocab_size},
        "batch_shape": list(input_ids.shape),
        "params_at_16_experts": params_at_16,
        "steps": step_records,
        "growth": growth,
        "promotion": promotion,
        "habit_cache": habit,
        "notes": [
            "tiny untrained prototype: 2 layers, d_model=64, Adhara2 ByteBPE tokenizer",
            "loss is masked answer-token CE; 3 optimizer steps only, not convergence",
            "validates wiring, birth-inert growth, active peak accounting, promotion rollback and habit cache",
            "no chat/action/emotion capability claim; state/emotion/patch-memory adapters are not wired yet",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "params_at_16_experts": result["params_at_16_experts"],
        "steps": step_records,
        "growth": [{k: g[k] for k in ("experts_total", "experts_promoted", "total_params",
                                      "active_expert_params", "active_params_router",
                                      "active_params_habit", "birth_logits_max_abs_change")}
                   for g in growth],
        "promotion": promotion,
        "habit": habit,
    }, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
