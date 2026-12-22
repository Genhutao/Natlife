"""Save a conservative parameter interpolation without modifying either input."""

import argparse
import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .quantity_net import SCHEMA, QuantityReader


def blend(name, base, update, fraction):
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between 0 and 1")
    for source in (name, base, update):
        if (
            not source.startswith("n1_quantity_")
            or not source.replace("_", "").isalnum()
        ):
            raise ValueError("invalid quantity checkpoint name")
    dest = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("quantity_blend_" + name + ".json")
    for p in (dest, report):
        if p.exists():
            raise FileExistsError(p)
    left, right = (QuantityReader.load(s).state_dict() for s in (base, update))
    if not torch.equal(left["emb.weight"], right["emb.weight"]):
        raise ValueError("incompatible frozen embeddings")
    weights = {k: torch.lerp(v, right[k], fraction) for k, v in left.items()}
    with dest.open("xb") as stream:
        torch.save({"model": weights, "schema": SCHEMA}, stream)
    stats = {
        "name": name,
        "base": base,
        "update": update,
        "fraction": fraction,
        "sources": {
            p.name: digest(p)
            for p in (
                Path(__file__),
                ROOT / "quantity_net.py",
                ROOT / "adapters" / (base + ".pt"),
                ROOT / "adapters" / (update + ".pt"),
            )
        },
        "sha256": digest(dest),
    }
    with report.open("x", encoding="utf8") as stream:
        json.dump(stats, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--update", required=True)
    parser.add_argument("--fraction", type=float, required=True)
    blend(**vars(parser.parse_args()))
