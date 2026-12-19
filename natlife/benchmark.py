"""Small CPU probe for Natlife's sparse capacity/active-peak contract.

Usage: python -m natlife.benchmark --out natlife/results/sparse_core_probe.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .sparse_core import NatlifeSparseConfig, NatlifeSparseFFN

ROOT = Path(__file__).resolve().parents[1]


def _time_steps(model: NatlifeSparseFFN, x: torch.Tensor, *, steps: int = 3,
                lr: float = 1e-3) -> dict[str, list[float]]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    fwd, bwd = [], []
    for _ in range(steps):
        t = time.perf_counter()
        out, aux = model(x)
        loss = out.pow(2).mean() + model.config.router_aux_weight * aux
        f = time.perf_counter() - t
        t = time.perf_counter()
        loss.backward()
        b = time.perf_counter() - t
        opt.step()
        opt.zero_grad(set_to_none=True)
        fwd.append(round(f * 1000, 3))
        bwd.append(round(b * 1000, 3))
    return {"forward_ms": fwd, "backward_ms": bwd}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "sparse_core_probe.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    cfg = NatlifeSparseConfig(d_model=64, expert_hidden=96, shared_hidden=64,
                              top_k=2, num_experts=4)
    model = NatlifeSparseFFN(cfg)
    x = torch.randn(2, 8, cfg.d_model)
    records = []
    for target in (4, 8, 16):
        before_add = None
        if model.num_experts < target:
            model.eval()
            with torch.no_grad():
                before_add, _ = model(x)
            while model.num_experts < target:
                model.add_expert(zero_output=True)  # inert: zero output, not routable
            with torch.no_grad():
                after_add, _ = model(x)
        else:
            with torch.no_grad():
                after_add, _ = model(x)
        birth_change = None
        if before_add is not None:
            birth_change = float((after_add - before_add).abs().max().item())
        timings = _time_steps(model, x, steps=3)
        rec = {
            "experts_total": model.num_experts,
            "experts_promoted": model.num_promoted,
            "top_k": model.k,
            "total_params": model.total_parameter_count(),
            "active_expert_params": model.active_expert_parameter_count(),
            "active_router_params": model.active_router_parameter_count(),
            "active_params": model.active_parameter_count(),
            "active_ratio": round(model.active_parameter_count() / model.total_parameter_count(), 4),
            "forward_ms_mean": round(statistics.fmean(timings["forward_ms"]), 3),
            "backward_ms_mean": round(statistics.fmean(timings["backward_ms"]), 3),
            "birth_output_max_abs_change": birth_change,
            "timings": timings,
        }
        records.append(rec)

    # Promotion is a separate versioned switch. Promoting a zero-output expert can
    # change top-k selection (displacing an old expert), so it is NOT birth-inert.
    model.eval()
    with torch.no_grad():
        pre_promote, _ = model(x)
    candidate = 4  # first inert expert
    model.promote_expert(candidate)
    with torch.no_grad():
        post_promote, _ = model(x)
    promotion_probe = {
        "expert_id": candidate,
        "zero_output": True,
        "experts_total": model.num_experts,
        "experts_promoted": model.num_promoted,
        "active_expert_params": model.active_expert_parameter_count(),
        "active_router_params": model.active_router_parameter_count(),
        "active_params": model.active_parameter_count(),
        "output_max_abs_change": float((post_promote - pre_promote).abs().max().item()),
        "note": "promotion may change top-k selection; do it as validated rollout/version switch, not birth-time change",
    }

    result = {
        "probe": "Natlife sparse core N0 contract",
        "config": {
            "d_model": cfg.d_model, "expert_hidden": cfg.expert_hidden,
            "shared_hidden": cfg.shared_hidden, "top_k": cfg.top_k,
        },
        "input_shape": list(x.shape),
        "torch": torch.__version__,
        "records": records,
        "promotion_probe": promotion_probe,
        "notes": [
            "only the sparse FFN is measured here; attention/state adapters are not included",
            "adding inert experts grows total_params while active_expert_params/active_router_params stay constant",
            "birth invariance holds because candidate experts are zero-output and excluded from routing",
            "promotion makes a zero-output expert routable; it can displace an old top-k expert, so promotion is a versioned switch",
            "naive linear router reads one row per promoted expert: active router params grow with promotions; strict bounded active peak requires hierarchical/cached/habit routing (next design step)",
            "top-k-only computation is covered by tests/test_natlife_core.py; not a language model, no capability claim",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({f"total={r['experts_total']}/promoted={r['experts_promoted']}": {
        "total_params": r["total_params"], "active_expert_params": r["active_expert_params"],
        "active_router_params": r["active_router_params"], "active_params": r["active_params"],
        "active_ratio": r["active_ratio"], "fwd_ms": r["forward_ms_mean"],
        "bwd_ms": r["backward_ms_mean"], "birth_change": r["birth_output_max_abs_change"],
    } for r in records}, ensure_ascii=False, indent=2))
    print("promotion_probe:", json.dumps(promotion_probe, ensure_ascii=False))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
