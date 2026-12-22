"""Replay training RNGs against the hand-written follow-up set, without storing samples."""

import json
from pathlib import Path
from random import Random
from unicodedata import category, normalize

import torch

from .continual import digest
from .role_continuity_contrast import sample as contrast
from .role_continuity_holdout import STORIES
from .role_continuity_lessons import sample as mixed
from .role_continuity_scope import sample as scoped
from .role_goal_diverse import sample as diverse
from .role_goal_examples import sample as basic

ROOT = Path(__file__).resolve().parent


def fold(text):
    return "".join(c for c in normalize("NFKC", text) if category(c)[0] not in "PZ")


def check():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = ROOT / "results" / "role_continuity_overlap.json"
    if output.exists():
        raise FileExistsError(output)
    targets = {x for _, texts in STORIES for x in texts}
    stripped = {fold(x) for x in targets}
    report = {
        "challenge": digest(ROOT / "role_continuity_holdout.py"),
        "source": digest(Path(__file__)),
        "authored_turns": sum(len(rows) for _, rows in STORIES),
        "unique": len(targets),
        "unique_without_punctuation": len(stripped),
        "courses": {},
    }
    for log, make in (
        ("role_goal_train_n1_role_goal", basic),
        ("role_goal_train_n1_role_goal_general", diverse),
        ("role_continuity_v1_train", mixed),
        ("role_continuity_v2_train", contrast),
        ("role_continuity_v3_train", scoped),
    ):
        stats = json.loads((ROOT / "results" / (log + ".json")).read_text(encoding="utf8"))
        r = Random(stats["seed"])
        size = stats["batch"] * stats["steps"]
        exact, common = set(), set()
        for _ in range(size):
            text = make(r).text
            if text in targets:
                exact.add(text)
            key = fold(text)
            if key in stripped:
                common.add(key)
        result = {
            "module": make.__module__,
            "samples": size,
            "seed": stats["seed"],
            "shared": sorted(exact),
            "shared_folded": sorted(common),
        }
        report["courses"][stats["name"]] = result
        print(stats["name"], result, flush=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    check()
