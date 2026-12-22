"""Check whether averaging successive fine tunes reduces forgetting (development only)."""

import json
from pathlib import Path

import torch

from .continual import digest
from .neural_dialogue import restore
from .role_continuity import Continuity
from .role_continuity_audit import legacy, metrics

ROOT = Path(__file__).resolve().parent
SOURCES = ("role_continuity_v2", "role_continuity_v3")


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    destination = ROOT / "results" / "role_continuity_average.json"
    if destination.exists():
        raise FileExistsError(destination)
    left, right = [restore(k) for k in SOURCES]
    if left["schema"] != right["schema"] or left["dictionary"] != right["dictionary"]:
        raise ValueError("different checkpoint geometry")
    report = {
        "source": digest(Path(__file__)),
        "threads": 1,
        "device": "cpu",
        "development_only": True,
        "inputs": {n: digest(ROOT / "adapters" / (n + ".pt")) for n in SOURCES},
        "candidates": {},
    }
    for num in (50, 75):
        name = f"role_continuity_avg{num}"
        path = ROOT / "adapters" / (name + ".pt")
        combined = {k: torch.lerp(left["reader"][k], v, num / 100) for k, v in right["reader"].items()}
        with path.open("xb") as stream:
            torch.save({**right, "reader": combined}, stream)
        model = Continuity.load(name)
        stats = metrics(model)["stats"]
        old = legacy(model)
        report["candidates"][name] = {
            "sha256": digest(path),
            "v3_share": num / 100,
            "stats": stats,
            "legacy": old,
        }
        print(name, stats, old["progression"], flush=True)
        print([k for k, x in old["transfer"].items() if x["hits"] != x["total"]])
    with destination.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    run()
