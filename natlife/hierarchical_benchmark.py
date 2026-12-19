"""Round-2 probe: hierarchical miss-path bound + cost metrics (CPU, tiny model)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .model import NatlifeConfig, NatlifeModel

ROOT = Path(__file__).resolve().parents[1]


def _rss_gb() -> float | None:
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e9, 3)
    except Exception:
        return None


def _make_model(router_mode: str, initial_experts: int) -> NatlifeModel:
    return NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=initial_experts, expert_hidden=96, shared_hidden=64,
        state_dim=24, router_mode=router_mode, num_groups=4, group_size=4,
        top_groups=1,
    ))


def _budget(m: NatlifeModel) -> dict:
    sp = m.blocks[0].sparse
    return {
        "experts_total": sp.num_experts,
        "experts_promoted": sp.num_promoted,
        "total_params": m.total_parameter_count(),
        "mandatory_core_params": m._core_parameter_count(),
        "active_expert_params": m.active_expert_parameter_count(),
        "active_router_bound_params": sum(
            b.sparse.active_router_parameter_count() for b in m.blocks),
        "active_total_router": m.active_parameter_count("router"),
        "active_total_habit": m.active_parameter_count("habit"),
        "last_router_rows_read": sum(
            getattr(b.sparse, "last_router_rows_read", 0) for b in m.blocks),
    }


def _timed_forward(m: NatlifeModel, ids: torch.Tensor, reps: int = 5) -> float:
    m.eval()
    times = []
    with torch.no_grad():
        for _ in range(reps):
            t = time.perf_counter()
            m(ids)
            times.append((time.perf_counter() - t) * 1000)
    return round(statistics.fmean(times), 3)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "hierarchical_probe.json")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    ids = torch.randint(0, 512, (2, 8))

    # --- hierarchical model: grow 8 -> 12 -> 16 inert experts (capacity 16)
    h = _make_model("hierarchical", 8).eval()
    with torch.no_grad():
        base = h(ids)["logits"]
    growth = []
    for target in (8, 12, 16):
        before = None
        if h.blocks[0].sparse.num_experts < target:
            with torch.no_grad():
                before = h(ids)["logits"]
            while h.blocks[0].sparse.num_experts < target:
                h.add_expert_all_layers()
            with torch.no_grad():
                after = h(ids)["logits"]
            birth = float((after - before).abs().max().item())
        else:
            birth = None
        with torch.no_grad():
            h(ids)
        rec = _budget(h)
        rec["birth_logits_max_abs_change"] = birth
        rec["forward_ms_mean"] = _timed_forward(h, ids)
        growth.append(rec)

    # Promote all 8 inert experts; candidate count and rows grow within fixed bound.
    for e in range(8, 16):
        h.promote_expert_all_layers(e)
    with torch.no_grad():
        h(ids)
    promoted = _budget(h)
    promoted["forward_ms_mean"] = _timed_forward(h, ids)

    # --- flat comparison at 16 promoted experts
    f = _make_model("flat", 16).eval()
    with torch.no_grad():
        f(ids)
    flat = _budget(f)
    flat["forward_ms_mean"] = _timed_forward(f, ids)

    # --- habit cache on hierarchical model (single token; cached top-k exact)
    h.eval()
    single = torch.tensor([[7]])
    with torch.no_grad():
        t = time.perf_counter(); first = h(single, route_cue="预算表核对"); miss_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); second = h(single, route_cue="预算表核对"); hit_ms = (time.perf_counter() - t) * 1000
    habit = {
        "first_sources": [r["source"] for r in first["route_info"]],
        "second_sources": [r["source"] for r in second["route_info"]],
        "second_router_rows_read": [r["router_rows_read"] for r in second["route_info"]],
        "logits_max_abs_diff": float((first["logits"] - second["logits"]).abs().max().item()),
        "miss_forward_ms": round(miss_ms, 3),
        "hit_forward_ms": round(hit_ms, 3),
        "cache_stats": h.route_cache_stats(),
    }

    # --- one training step (masked loss) for timing/backward sanity
    h.train()
    opt = torch.optim.AdamW(h.parameters(), lr=1e-3)
    labels = torch.full_like(ids, -100)
    labels[:, 4:] = ids[:, 4:]
    steps = []
    for _ in range(3):
        t = time.perf_counter(); out = h(ids, labels=labels); fwd = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); out["loss"].backward(); bwd = (time.perf_counter() - t) * 1000
        opt.step(); opt.zero_grad(set_to_none=True)
        steps.append({"loss": round(float(out["loss"].detach()), 4),
                      "forward_ms": round(fwd, 2), "backward_ms": round(bwd, 2)})

    result = {
        "probe": "Natlife Round 2 hierarchical router + cost metrics (tiny CPU model)",
        "config": {"d_model": 64, "n_layers": 2, "top_k": 2, "num_groups": 4,
                   "group_size": 4, "top_groups": 1, "capacity": 16, "vocab_size": 512},
        "growth_inert": growth,
        "promoted_16": promoted,
        "flat_16": flat,
        "habit_cache": habit,
        "steps": steps,
        "rss_gb": _rss_gb(),
        "notes": [
            "tiny untrained model; not a capability or real-device result",
            "hierarchical miss path rows read <= G + top_groups*S = 8; flat reads 16 at 16 experts",
            "capacity is explicit (G*S=16); beyond capacity needs a new level/limit",
            "inert growth preserves birth output and active expert/router budget; promotion is a versioned switch",
            "RSS is process current RSS, not peak device memory or energy; energy estimation deferred",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "growth_inert": [{k: g[k] for k in ("experts_total", "experts_promoted", "total_params",
                                            "active_expert_params", "active_router_bound_params",
                                            "active_total_router", "last_router_rows_read",
                                            "birth_logits_max_abs_change", "forward_ms_mean")}
                         for g in growth],
        "promoted_16": {k: promoted[k] for k in ("experts_total", "experts_promoted", "active_router_bound_params",
                                                  "active_total_router", "last_router_rows_read", "forward_ms_mean")},
        "flat_16": {k: flat[k] for k in ("experts_total", "experts_promoted", "active_router_bound_params",
                                          "active_total_router", "last_router_rows_read", "forward_ms_mean")},
        "habit_cache": habit,
        "steps": steps,
        "rss_gb": result["rss_gb"],
    }, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
