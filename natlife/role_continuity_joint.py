"""Development comparison of two successive route readers. Preserve the motion head."""

from pathlib import Path

import torch

from .neural_dialogue import restore
from .role_continuity_final import run

ROOT = Path(__file__).resolve().parent


def average(more_recent=False):
    name = "role_continuity_joint75" if more_recent else "role_continuity_joint"
    path = ROOT / "adapters" / (name + ".pt")
    first = restore("role_continuity_travel")
    second = restore("role_continuity_revisions")
    for head in ("motion", "voice"):
        if any(not torch.equal(value, first[head][k]) for k, value in second[head].items()):
            raise ValueError("voice layers changed")
    merged = {
        k: torch.lerp(first["reader"][k], x, 0.75 if more_recent else 0.5)
        for k, x in second["reader"].items()
    }
    with path.open("xb") as stream:
        torch.save({**second, "reader": merged}, stream)
    run(name)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--more-recent", action="store_true")
    average(**vars(p.parse_args()))
