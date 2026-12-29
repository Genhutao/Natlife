"""Low-thread Adhara LoRA fit on the filtered translation bootstrap."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import torch

from .continual import digest

ROOT = Path(__file__).resolve().parents[1]
from .distill import train_lora

SOURCE = ROOT / "natlife" / "adapters" / "studio" / "translation_bootstrap_v4.jsonl"
STORE = ROOT / "natlife" / "adapters" / "studio"
RESULTS = ROOT / "natlife" / "results"


def load_rows(path=SOURCE):
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty translation dataset")
    return rows


def split_rows(rows):
    train = [r for r in rows if r.get("meta", {}).get("part") == "train"]
    dev = [r for r in rows if r.get("meta", {}).get("part") == "dev"]
    if not train or not dev:
        raise ValueError("missing train or dev translation rows")
    return train, dev


def write_jsonl(path, rows):
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    Path(path).write_bytes(payload)
    return sha256(payload).hexdigest()


def fit(tag="translation_v4", *, threads=2, epochs=1, lr=3e-4, rank=8, seed=7, grad_accum=4, source=SOURCE):
    if not tag.replace("_", "").isalnum() or threads < 1:
        raise ValueError("invalid fit arguments")
    source = Path(source)
    train_path = STORE / f"{tag}.train.jsonl"
    dev_path = STORE / f"{tag}.dev.jsonl"
    adapter = STORE / f"{tag}.pt"
    report = RESULTS / f"train_{tag}.json"
    if any(path.exists() for path in (train_path, dev_path, adapter, report)):
        raise FileExistsError(tag)
    rows = load_rows(source)
    train, dev = split_rows(rows)
    train_sha, dev_sha = write_jsonl(train_path, train), write_jsonl(dev_path, dev)
    torch.set_num_threads(int(threads))
    metrics = train_lora(
        train_path, adapter, epochs=epochs, lr=lr, r=rank, alpha=2.0 * rank,
        max_target_tokens=64, seed=seed, grad_accum=grad_accum,
    )
    counts = Counter((r["meta"]["target_language"], r["meta"]["part"]) for r in rows)
    payload = dict(
        tag=tag, source=str(source), source_sha256=digest(source),
        train=len(train), dev=len(dev), train_sha256=train_sha, dev_sha256=dev_sha,
        counts={f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
        threads=threads, adapter=str(adapter), adapter_sha256=digest(adapter),
        metrics=metrics,
        scope="Small local translation LoRA candidate. Dev rows are excluded from training; no promotion to the selected chat model.",
    )
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="translation_v4")
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--grad-accum", type=int, default=4)
    args = p.parse_args()
    info = fit(**vars(args))
    print(json.dumps({k: info[k] for k in ("tag", "train", "dev", "threads", "adapter", "metrics")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
