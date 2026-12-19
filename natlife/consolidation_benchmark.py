"""Round-4 probe: offline consolidation/growth loop (memory, habits, adapter, expert gate)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fusion.patch_memory import PatchMemory, PatchStore
from .consolidation import OfflineConsolidator
from .habits import HabitLibrary
from .model import NatlifeConfig, NatlifeModel

ROOT = Path(__file__).resolve().parents[1]


def _probes(seqs, sv):
    return [{"input_ids": torch.tensor([s]), "labels": torch.tensor([s]), "state_vec": sv}
            for s in seqs]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "natlife" / "results" / "consolidation_probe.json")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)

    mem = PatchMemory(PatchStore(":memory:"))
    for gist, detail in [("周一核对预算表到第 36 行", "回执 rc_1"),
                         ("周二核对预算表到第 37 行", "回执 rc_2")]:
        mem.remember_episode(scope="personal", gist=gist, cues=["预算表"], theme="预算表",
                             details=[{"content": detail}], source_refs=["budget_table"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="128,460 元",
                  source_refs=["budget_table"], cues=["预算表", "金额"])
    mem.add_claim(scope="personal", subject="预算表", predicate="金额", value="131,200 元",
                  source_refs=["budget_table/v3"], cues=["预算表", "金额"])
    lib = HabitLibrary(":memory:")
    model = NatlifeModel(NatlifeConfig(
        vocab_size=512, d_model=32, n_heads=4, n_kv_heads=2, n_layers=2,
        max_seq_len=32, local_window_size=16, global_attn_every=2,
        top_k=2, initial_experts=4, expert_hidden=48, shared_hidden=32,
        state_dim=24, router_mode="flat",
    ))
    con = OfflineConsolidator(model=model, patch_memory=mem, habit_library=lib)
    memory = con.consolidate_memory(summary="预算表已核对到第 37 行")
    habits = con.consolidate_habits([
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": True},
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": True},
        {"cues": ["预算表", "核对"], "expert_ids": [0, 1], "success": True, "verified": False},
    ], now="2026-12-19T09:00:00+00:00")

    sv = torch.randn(1, 24)
    train = _probes([
        [7, 8, 9, 10, 11, 12, 13, 14], [7, 8, 9, 10, 11, 12, 13, 15],
        [7, 8, 9, 10, 11, 12, 13, 16], [7, 8, 9, 10, 11, 12, 13, 17],
        [20, 21, 22, 23, 24, 25, 26, 27], [20, 21, 22, 23, 24, 25, 26, 28],
        [20, 21, 22, 23, 24, 25, 26, 29], [20, 21, 22, 23, 24, 25, 26, 30],
    ], sv)
    val = _probes([[7, 8, 9, 10, 11, 12, 13, 18],
                   [20, 21, 22, 23, 24, 25, 26, 31]], sv)
    adapter = con.validate_and_update_adapter(train, val, steps=30, lr=0.05,
                                              min_delta=1e-3, max_regression=1e-3)

    ids = torch.tensor([[1, 2, 3, 4]])
    probes = [{"input_ids": ids, "labels": ids}]
    good = model.add_expert_all_layers(zero_output=True)
    bad = model.add_expert_all_layers(zero_output=True)
    good_res = con.validate_expert_candidate(
        good, probes, eval_fn=lambda m, _p: 0.5 if bool(m.blocks[0].sparse.promoted_mask[good].item()) else 1.0)
    bad_res = con.validate_expert_candidate(
        bad, probes, eval_fn=lambda m, _p: 1.2 if bool(m.blocks[0].sparse.promoted_mask[bad].item()) else 1.0)
    deletion = con.delete_source("budget_table/v3")

    result = {
        "probe": "Natlife Round 4 offline consolidation/growth loop (tiny model)",
        "memory": {"concepts": len(memory["concepts"]), "conflicts": len(memory["conflicts"]),
                   "rehearsal_items": memory["rehearsal_items"], "weights_changed": memory["weights_changed"]},
        "habits": {"traces": habits["traces"], "active_habits": habits["active_habits"]},
        "adapter_update": adapter,
        "expert_gate": {"good": good_res, "bad": bad_res},
        "deletion": {"deleted_patch_ids": len(deletion["deleted_patch_ids"])},
        "audit_events": [e["event"] for e in con.audit.read()],
        "notes": [
            "tiny untrained model; adapter update uses held-out last-token probes; expert gate uses a controlled validation metric",
            "no large-scale capability claim; shared/base weights verified unchanged by digest",
            "memory consolidation/deletion and habit consolidation are real patch/habit operations",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
