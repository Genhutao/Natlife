"""Read-only leave-one-pair-out audit of the teaching intervention signal."""

import json
from collections import Counter

import torch

from .compositional_trajectory_run import ROOT, check
from .continual import digest
from .induction_eval import commit
from .program_actions_run import snapshot
from .typed_actions import Trace, fit_penalty, signature_examples
from .typed_actions_course import EXPERIMENT, development, evidence
from .typed_actions_develop import REPORT

OUT = ROOT / "results/typed_actions_signal.json"


def held_pairs(rows, problems):
    check(
        len(rows) == len(problems) and len(rows) % 2 == 0, "invalid intervention pairs"
    )
    counts = Counter()
    for i in range(0, len(rows), 2):
        keep = rows[:i] + rows[i + 2 :]
        inputs = problems[:i] + problems[i + 2 :]
        weights, _ = fit_penalty(keep, inputs)
        original, changed = rows[i : i + 2]
        check(
            original["role"] == "original"
            and changed["role"] == "changed"
            and original["index"] == changed["index"]
            and original["status"] == "small_cases_passed",
            "unordered or invalid calibration pair",
        )
        args, result = signature_examples(problems[i][2])
        baseline = Trace(original["answer"], args, result).vector()
        after = Trace(changed["answer"], args, result).vector()
        delta = sum(
            w * (a - b) for w, a, b in zip(weights, after, baseline, strict=True)
        )
        actual = changed["status"] in ("runtime", "timeout", "initialization")
        if actual:
            counts["detected" if delta > 0.25 else "missed"] += 1
        else:
            counts["false_alarm" if delta > 0.25 else "not_flagged"] += 1
    return {
        key: counts[key] for key in ("detected", "missed", "false_alarm", "not_flagged")
    }


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, rows, _ = snapshot()
    fit, _ = development(rows)
    results, problems = evidence(fit)
    _, stats = fit_penalty(results, problems)
    dev = json.loads(REPORT.read_text(encoding="utf8"))
    check(
        stats == dev["architecture"]["interventions"]
        and digest(EXPERIMENT) == dev["metadata"]["interventions"],
        "changed intervention data or penalty learning",
    )
    output = {
        "protocol": "Remove both the original and its mutation before fitting each fold. "
        "All pairs are from the teaching partition. No execution during this audit.",
        "interventions": digest(EXPERIMENT),
        "source": digest(ROOT / "typed_actions_signal.py"),
        "development": digest(REPORT),
        "threshold": 0.25,
        "originals": dict(Counter(r["status"] for r in results[::2])),
        "mutations": dict(Counter(r["status"] for r in results[1::2])),
        "in_sample": stats,
        "leave_one_pair_out": held_pairs(results, problems),
    }
    print(output["leave_one_pair_out"], flush=True)
    if OUT.exists():
        check(
            json.loads(OUT.read_text(encoding="utf8")) == output, "signal report drift"
        )
        print("audited", digest(OUT))
    else:
        print("saved", commit(OUT, output))


if __name__ == "__main__":
    main()
