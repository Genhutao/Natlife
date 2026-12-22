"""Re-run the fixed interference suite and diagnose rejected movement events."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .quantity_interference import audit, situations
from .quantity_net import OPS, SLOTS, QuantityReader, code, read


@torch.inference_mode()
def diagnosis(name, seed):
    net = QuantityReader.load(name)
    texts = [row[1] for row in situations(seed) if row[0] == "gain"]
    op, _, _, offsets = net(*code(texts))
    start = 2 * SLOTS.index("owner")
    owner = offsets[:, start : start + 2]
    pointers = owner.argmax(-1).tolist()
    return {
        "n": len(texts),
        "op": dict(Counter(OPS[i] for i in op.argmax(-1).tolist())),
        "plus_min_probability": float(op.softmax(-1)[:, OPS.index("plus")].min()),
        "owner_pointers": dict(Counter(f"{a},{b}" for a, b in pointers)),
        "owner_min_confidence": owner.softmax(-1).amax(-1).amin(0).tolist(),
        "rejected_at_decode": sum(e is None for e in read(net, texts)),
    }


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=62851)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if not args.tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    dest = ROOT / "results" / f"quantity_interference_{args.tag}.json"
    if dest.exists():
        raise FileExistsError(dest)
    report = {
        "seed": args.seed,
        "notes": "Same original 36 related variants per group. Decode probes inspect raw model outputs only.",
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "quantity_interference.py",
                ROOT / "quantity_runtime.py",
                ROOT / "quantity_net.py",
                ROOT / "quantity_machine.py",
                ROOT / "adapters" / "n1_quantity_machine.pt",
            )
        },
        "models": {},
    }
    for name in args.names:
        row = audit(name, args.seed)
        row["gain_diagnosis"] = diagnosis(name, args.seed)
        print(name, row["gain_diagnosis"], flush=True)
        report["models"][name] = row
    with dest.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
