"""Post-judgment paired audit. Explicitly separate outcomes involving a training match."""

import json
from collections import Counter

from . import program_actions_run as prior
from .compositional_trajectory_run import ROOT, check
from .continual import digest
from .induction_eval import commit
from .program_provenance import fingerprint
from .typed_actions_run import DETAIL, REPORT, SEAL

OUTPUT = ROOT / "results/typed_actions_pairs.json"
PASS = "small_cases_passed"
COMPLETE = ("wrong", PASS)


def outcomes(rows):
    return {
        "statuses": dict(Counter(r["status"] for r in rows)),
        "samples_passed": sum(r["passed"] for r in rows),
        "samples": sum(r["total"] for r in rows),
        "nonempty": sum(bool(r["answer"]) for r in rows),
        "matched": sum(r["origin"]["overlap"] for r in rows),
        "completed": sum(r["status"] in COMPLETE for r in rows),
        "passed": sum(r["status"] == PASS for r in rows),
    }


def compare_panel(pairs):
    for first, second in pairs:
        check(
            first["question_sha256"] == second["question_sha256"]
            and first["total"] == second["total"],
            "different questions",
        )
    return {
        "questions": len(pairs),
        "old": outcomes([a for a, b in pairs]),
        "new": outcomes([b for a, b in pairs]),
        "runtime_to_returned": sum(
            a["status"] == "runtime" and b["status"] in COMPLETE for a, b in pairs
        ),
        "returned_to_runtime": sum(
            a["status"] in COMPLETE and b["status"] == "runtime" for a, b in pairs
        ),
        "both_passed": sum(a["status"] == b["status"] == PASS for a, b in pairs),
        "won": sum(a["status"] != PASS and b["status"] == PASS for a, b in pairs),
        "lost": sum(a["status"] == PASS and b["status"] != PASS for a, b in pairs),
    }


def panels(before, after):
    pairs = list(zip(before, after, strict=True))
    clean = [
        (a, b)
        for a, b in pairs
        if not a["origin"]["overlap"] and not b["origin"]["overlap"]
    ]
    live = [(a, b) for a, b in clean if a["answer"] and b["answer"]]
    return {
        "all": compare_panel(pairs),
        "neither_matched": compare_panel(clean),
        "neither_matched_both_nonempty": compare_panel(live),
        "new_answer_matched": compare_panel(
            [(a, b) for a, b in pairs if b["origin"]["overlap"]]
        ),
    }


def read(report_path, detail_path, seal_path, key):
    summary = json.loads(report_path.read_text(encoding="utf8"))
    raw = json.loads(detail_path.read_text(encoding="utf8"))
    seal = json.loads(seal_path.read_text(encoding="utf8"))
    check(
        summary[key] == digest(detail_path)
        and summary["seal"] == raw["seal"] == digest(seal_path),
        "archive drift",
    )
    for name, rows in raw["suites"].items():
        for item, row in zip(seal["frozen"][name], rows, strict=True):
            check(
                all(row[k] == v for k, v in item.items())
                and row["submission"] == fingerprint(item["answer"]),
                "submission drift",
            )
        stats = summary["suites"][name]
        check(
            Counter(r["status"] for r in rows) == stats["status"]
            and sum(r["passed"] for r in rows) == stats["samples_passed"],
            "status drift",
        )
    return raw["suites"]


def main():
    before = read(prior.REPORT, prior.DETAIL, prior.SEAL, "details")
    after = read(REPORT, DETAIL, SEAL, "detail")
    result = {
        "protocol": "Descriptive paired subsets only. Do not substitute subset sizes for the original "
        "whole-task denominators. A returned value may still be wrong.",
        "source": digest(ROOT / "typed_actions_audit.py"),
        "prior": digest(prior.REPORT),
        "current": digest(REPORT),
        "panels": {name: panels(rows, after[name]) for name, rows in before.items()},
        "rebound": {
            name: outcomes([r for r in rows if r["diag"].get("mode") == "rebind"])
            for name, rows in after.items()
        },
    }
    if OUTPUT.exists():
        check(
            json.loads(OUTPUT.read_text(encoding="utf8")) == result,
            "paired report drift",
        )
        print("audited", digest(OUTPUT))
    else:
        print("saved", commit(OUTPUT, result))


if __name__ == "__main__":
    main()
