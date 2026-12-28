"""Read-only diagnostics for mmap-safe joint LoRA resume checkpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from math import isfinite

import torch


def _windows(values, count=4):
    if not values:
        return []
    width = max(1, len(values) // count)
    return [round(sum(values[i:i + width]) / len(values[i:i + width]), 5)
            for i in range(0, len(values), width)][:count]


def summarize(trace):
    grouped = defaultdict(list)
    for row in trace:
        kind, loss = row.get("kind"), row.get("loss")
        if not isinstance(kind, str) or not isinstance(loss, (int, float)) or not isfinite(loss):
            raise ValueError("invalid trace row")
        norms = row.get("norms") or {}
        gradient = sum(float(x) for x in norms.values()) if isinstance(norms, dict) else 0.0
        grouped[kind].append((float(loss), gradient))
    out = {}
    for kind, pairs in sorted(grouped.items()):
        losses = [pair[0] for pair in pairs]
        gradients = [pair[1] for pair in pairs]
        tail = losses[-50:]
        out[kind] = dict(steps=len(pairs), mean_loss=round(sum(losses) / len(losses), 5),
                         last50_loss=round(sum(tail) / len(tail), 5),
                         loss_windows=_windows(losses), median_gradient=round(median(gradients), 5))
    return dict(steps=len(trace), kinds=out)


def report(state):
    saved = torch.load(state, map_location="cpu", weights_only=True, mmap=True)
    trace = saved["trace"]
    spec = saved["spec"]
    curriculum = spec.get("curriculum") or {}
    return dict(
        state=str(state), cursor=len(trace), planned=curriculum.get("steps"),
        elapsed=round(float(saved.get("elapsed", 0.0)), 2), rank=spec.get("rank"),
        trainable=spec.get("trainable"), modules=spec.get("modules"), parent=spec.get("parent"),
        rates=spec.get("rates"), paper_method=spec.get("paper_method"),
        metrics=summarize(trace),
        scope="Training-loss and gradient-norm diagnostics only. They do not measure holdout code, memory, safety or general language ability.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = report(args.state)
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.out:
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf8")
        print(args.out)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
