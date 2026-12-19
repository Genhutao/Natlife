"""A8 cost probe: tiny measured CPU costs + analytical personal-v0 budget.

Honest boundaries:
- tiny prototype timings/RSS are measured on this CPU machine;
- personal-v0 target numbers are analytical parameter/memory estimates for an
  untrained architecture, not measured device performance;
- energy is a CPU-time * assumption (15W/45W package) proxy, not a hardware
  power-meter measurement.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from .model import NatlifeConfig, NatlifeModel

ROOT = Path(__file__).resolve().parents[1]

TARGET_V0 = {
    "name": "personal-v0-analytical",
    "vocab_size": 32768, "d_model": 512, "n_heads": 8, "n_kv_heads": 2,
    "n_layers": 8, "top_k": 2, "num_groups": 8, "group_size": 8,
    "top_groups": 1, "initial_experts": 16, "expert_hidden": 1536,
    "shared_hidden": 512, "state_dim": 24, "state_adapter_hidden": 64,
    "tie_embeddings": True,
}


def analytical_budget(cfg: dict) -> dict:
    d = cfg["d_model"]
    n_layers = cfg["n_layers"]
    vocab = cfg["vocab_size"]
    g, s = cfg["num_groups"], cfg["group_size"]
    capacity = g * s
    k = min(cfg["top_k"], cfg["top_groups"] * s)
    head_dim = d // cfg["n_heads"]
    kv_dim = cfg["n_kv_heads"] * head_dim
    attn = d * (d + 2 * kv_dim) + d * d
    norms = 2 * d
    shared = 2 * d * cfg["shared_hidden"] + cfg["shared_hidden"] + d
    expert = 2 * d * cfg["expert_hidden"] + cfg["expert_hidden"] + d
    router_total = (g + capacity) * (d + 1)
    router_active = (g + cfg["top_groups"] * s) * (d + 1)
    sa = cfg["state_adapter_hidden"]
    state_adapter = (cfg["state_dim"] * sa + sa) + (sa * n_layers * 2 * d + n_layers * 2 * d)
    embed = vocab * d
    core = embed + n_layers * (attn + norms + shared) + d + state_adapter
    total_initial = core + n_layers * (cfg["initial_experts"] * expert + router_total)
    total_capacity = core + n_layers * (capacity * expert + router_total)
    active = core + n_layers * (k * expert + router_active)
    return {
        "config": cfg,
        "capacity_experts": capacity, "initial_experts": cfg["initial_experts"],
        "k_bound": k,
        "core_params": core,
        "active_expert_params": n_layers * k * expert,
        "active_router_params": n_layers * router_active,
        "total_params_initial": total_initial,
        "total_params_capacity": total_capacity,
        "active_params": active,
        "active_ratio_initial": round(active / total_initial, 4),
        "active_ratio_capacity": round(active / total_capacity, 4),
        "memory_fp32_gb": {
            "initial": round(total_initial * 4 / 1e9, 3),
            "capacity": round(total_capacity * 4 / 1e9, 3),
            "active": round(active * 4 / 1e9, 3),
        },
        "memory_bf16_gb": {
            "initial": round(total_initial * 2 / 1e9, 3),
            "capacity": round(total_capacity * 2 / 1e9, 3),
            "active": round(active * 2 / 1e9, 3),
        },
        "note": "analytical estimate for untrained architecture; not a measured device result",
    }


def _mem() -> dict:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return {"rss_gb": round(info.rss / 1e9, 3),
                "peak_rss_gb": round(getattr(info, "peak_wset", info.rss) / 1e9, 3)}
    except Exception:
        return {"rss_gb": None, "peak_rss_gb": None}


def measure_tiny(*, reps: int = 20, threads: int = 8, seed: int = 51) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=64, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=8, expert_hidden=96, shared_hidden=64,
        state_dim=24, router_mode="hierarchical", num_groups=4, group_size=4,
        top_groups=1,
    )).eval()
    ids = torch.randint(0, 512, (2, 8))
    with torch.no_grad():
        model(ids)  # warmup
        lat, cpu = [], []
        for _ in range(reps):
            t = time.perf_counter(); c = time.process_time()
            model(ids)
            lat.append((time.perf_counter() - t) * 1000)
            cpu.append(time.process_time() - c)
    # Habit cache hit vs miss (single token; exact route).
    single = torch.tensor([[7]])
    with torch.no_grad():
        model(single, route_cue="cost-cue")  # warmup / miss
        miss, hit = [], []
        for i in range(min(10, reps)):
            t = time.perf_counter(); model(single, route_cue=f"miss-{i}"); miss.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); model(single, route_cue=f"miss-{i}"); hit.append((time.perf_counter() - t) * 1000)
    lat_sorted = sorted(lat)
    p50 = lat_sorted[len(lat_sorted) // 2]
    p95 = lat_sorted[max(0, int(len(lat_sorted) * 0.95) - 1)]
    cpu_mean = statistics.fmean(cpu)
    energy = {f"assume_{w}w_mj": round(cpu_mean * w, 3) for w in (15, 45)}
    return {
        "reps": reps, "threads": threads,
        "model": "Natlife tiny (2 layers, d=64, G=4/S=4, 8 promoted/16 capacity, state_dim=24)",
        "total_params": model.total_parameter_count(),
        "active_params_router": model.active_parameter_count("router"),
        "active_params_habit": model.active_parameter_count("habit"),
        "forward_ms": {"mean": round(statistics.fmean(lat), 3), "p50": round(p50, 3),
                       "p95": round(p95, 3)},
        "cpu_seconds_mean": round(cpu_mean, 6),
        "energy_proxy": {**energy, "assumption": "CPU process time * assumed package watts; not measured"},
        "habit_cache_ms": {"miss_mean": round(statistics.fmean(miss), 3),
                           "hit_mean": round(statistics.fmean(hit), 3)},
        "memory": _mem(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "cost_probe.json")
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args(argv)
    target = analytical_budget(TARGET_V0)
    tiny = measure_tiny(reps=args.reps)
    a6 = None
    bp = ROOT / "natlife" / "results" / "behavior_probe.json"
    if bp.is_file():
        b = json.loads(bp.read_text(encoding="utf-8"))
        a6 = {"train_seconds": b["action_policy"]["train_seconds"],
              "eval_ms": b["action_policy"]["eval_ms"],
              "rss_gb": b.get("rss_gb")}
    result = {
        "probe": "Natlife A8 cost/device probe",
        "tiny_measured": tiny,
        "target_personal_v0_analytical": target,
        "a6_reference": a6,
        "notes": [
            "tiny timings/RSS measured on this CPU machine; target personal-v0 is analytical only",
            "energy is a CPU-time*assumed-watts proxy, not hardware power measurement",
            "device peak memory/energy and real-scale latency remain R3/R1 resource-gated",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "tiny": {k: tiny[k] for k in ("forward_ms", "habit_cache_ms", "energy_proxy", "memory",
                                      "total_params", "active_params_router")},
        "target": {k: target[k] for k in ("total_params_initial", "total_params_capacity",
                                           "active_params", "active_ratio_capacity",
                                           "memory_fp32_gb")},
        "a6_reference": a6,
    }, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
