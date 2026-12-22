"""Break down strict outcomes by question position and actual evidence availability."""

import argparse
import json
from collections import Counter, defaultdict

from .concept_train import ROOT


def analyze(rows):
    cells = defaultdict(Counter)
    seen = set()
    for row in rows:
        index = (row["i"], row["j"])
        if index in seen:
            raise ValueError("repeated turn")
        seen.add(index)
        key = f"{row['kind']}/{row['j'] + 1}"
        c = cells[key]
        c["n"] += 1
        refs = set(row["gold"])
        picked = set(row["selected"])
        full = refs <= picked
        right = row["text"].strip(" 。？！.,!?\n") == row["expected"]
        hit = bool(row["hit"])
        if right and not hit:
            raise ValueError("inconsistent match")
        c["complete"] += int(full)
        c["exact"] += int(right)
        c["grounded_exact"] += int(full and right)
        c["extra_text"] += int(hit and not right)
        c["missed_with_evidence"] += int(full and not hit)
        c["missed_without_evidence"] += int(not full and not hit)
        c["hit_missing_evidence"] += int(not full and hit)
    if not cells:
        raise ValueError("missing turns")
    return dict(sorted(cells.items()))


def run(tag):
    path = ROOT / "adapters" / f"selected_probe_{tag}.jsonl"
    result = ROOT / "results" / f"selected_probe_{tag}.json"
    metrics = json.loads(result.read_text(encoding="utf8"))["arm"]
    with path.open(encoding="utf8") as f:
        cells = analyze(map(json.loads, f))
    total = sum(cells.values(), Counter())
    keys = {"exact": "exact", "complete": "sources_complete", "grounded_exact": "grounded", "n": "n"}
    if (
        any(total[k] != metrics[v] for k, v in keys.items())
        or total["exact"] + total["extra_text"] != metrics["unopposed_string"]
    ):
        raise ValueError("turn file and summary disagree")
    return cells


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    args = parser.parse_args()
    if not args.tag.replace("_", "").isalnum():
        parser.error("unexpected characters in experiment name")
    print(json.dumps(run(args.tag), indent=2))
