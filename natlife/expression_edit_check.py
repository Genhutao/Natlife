"""Replay the synthetic validation split through the actual acceptance gates."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from random import Random

import torch

from .concept_train import ROOT
from .expression import token
from .expression_edit import NAME, Editor, _spans, bind
from .expression_edit_fit import digest
from .expression_edit_lessons import sample
from .request_program import Incomplete, compile_atoms


def replay(name):
    report = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(ROOT / "adapters" / (name + ".pt")) != report["sha256"]:
        raise ValueError("different weights")
    if any(digest(ROOT / (s + ".py")) != h for s, h in report["source"].items()):
        raise ValueError("different training sources")
    rng = Random(report["seed"])
    draws = {}
    while len(draws) < report["samples"] + report["validation"]:
        row = sample(rng)
        draws[tuple(map(token, row[0]))] = row
    rows = list(draws.values())
    rng.shuffle(rows)
    del draws
    editor = Editor.load(name)
    counts = Counter()
    for text, action, stance, labels in rows[: report["validation"]]:
        old, new = _spans(text, labels) if action != "other" else ((), ())
        # Supply a compatible source and an independent sentinel value. An
        # accidental edit of the result is observable without executing math.
        rhs = old[-1] if old and isinstance(old[-1], Fraction) else Fraction(13)
        op = old[0] if old and isinstance(old[0], str) else "times"
        source = compile_atoms((Fraction(172), op, rhs))
        sentinel = Fraction(713)
        got = editor.read(text, source, sentinel)
        if action == "other":
            counts["negative"] += 1
            counts["negative_captured"] += int(got is not None)
            counts["negative_program"] += int(got is not None and got.program is not None)
            continue
        try:
            expected = bind(action, source, sentinel, old, new)
        except Incomplete:
            expected = None
        group = "valid" if expected else "ambiguous"
        counts[group] += 1
        if got is None:
            counts[group + "_missed"] += 1
        elif (got.action, got.attitude, got.program, got.fail) == (
            action, stance, expected, "" if expected else "clarify",
        ):
            counts[group + "_exact"] += 1
        elif got.program is None:
            counts[group + "_extra_clarify"] += 1
        else:
            counts[group + "_wrong"] += 1
    return dict(
        model=name, sha256=report["sha256"], validation=report["validation"],
        scope="Acceptance and binding on synthetic labels. No policy, execution or live dialogue.",
        counts=dict(sorted(counts.items())),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--save", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = json.dumps(replay(args.name), indent=2)
    if args.save:
        with (ROOT / "results" / ("check_" + args.name + ".json")).open("x", encoding="utf8") as f:
            f.write(result + "\n")
    print(result)
