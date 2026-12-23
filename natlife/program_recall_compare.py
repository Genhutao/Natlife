"""Compare two already sealed, already executed runs without new attempts.

The question identifiers and sample counts must match before inspection.
No generated code is executed. Cue overlap concerns the recurrent writer
alone. It is a diagnostic, not a measure of semantic correctness.
"""

import ast
import json
from collections import Counter
from pathlib import Path

import torch

from .compositional_trajectory_run import check
from .continual import digest
from .order_fit import ROOT, STORE
from .order_run import tasks
from .program_provenance import fingerprint, structural
from .program_recall import cues
from .program_recall_fit import WEIGHTS

REPORT = ROOT / "results/program_recall_comparison.json"


def verified(tag, report, groups):
    path = ROOT / "results" / report
    summary = json.loads(path.read_bytes())
    seal = STORE / (tag + "_seal.json")
    receipt = STORE / (tag + "_receipt.json")
    detail = STORE / (tag + "_verdicts.json")
    expected = digest(seal)
    check(summary["seal"] == expected == json.loads(receipt.read_bytes())["seal"], "wrong seal")
    check(summary["detail"] == digest(detail), "verdict digest changed")
    frozen = json.loads(seal.read_bytes())
    raw = json.loads(detail.read_bytes())
    check(frozen["metadata"] == summary["metadata"] and raw["seal"] == expected, "different experiment")
    check(summary["attempts"] == 1 and summary["pyodide"] == "0.27.7", "judge drift")
    check(
        set(groups) == set(frozen["answers"]) == set(raw["verdicts"]) == set(summary["suites"]),
        "suite drift",
    )
    for k, problems in groups.items():
        rows = raw["verdicts"][k]
        for (q, _), f, r in zip(problems, frozen["answers"][k], rows, strict=True):
            check(
                f["question_sha256"] == fingerprint(q)
                and all(r[key] == value for key, value in f.items()),
                "prediction drift",
            )
            check(r["submission"] == fingerprint(r["answer"]), "submission drift")
            check(
                (r["passed"] == r["total"]) == (r["status"] == "small_cases_passed")
                and 0 <= r["passed"] <= r["total"],
                "invalid verdict",
            )
        stats = summary["suites"][k]
        check(
            (
                len(rows),
                sum(r["total"] for r in rows),
                sum(r["passed"] for r in rows),
                sum(r["passed"] == r["total"] for r in rows),
            )
            == (stats["questions"], stats["samples"], stats["samples_passed"], stats["passed"]),
            "invalid group totals",
        )
    return raw["verdicts"], digest(path), summary["metadata"]["model"]


def outcome(text):
    if not text.strip():
        return "empty"
    try:
        ast.parse(text)
        return "parsed"
    except SyntaxError as error:
        if isinstance(error, IndentationError):
            return "indentation"
        if any(token in error.msg for token in ("unmatched", "never closed", "does not match")):
            return "delimiter"
        return "other_syntax"


def compare(old, new):
    totals = Counter()
    for a, b in zip(old, new, strict=True):
        check(
            a["question_sha256"] == b["question_sha256"] and a["total"] == b["total"], "unmatched trials"
        )
        first = a["passed"] == a["total"]
        second = b["passed"] == b["total"]
        totals.update(
            questions=1,
            samples=a["total"],
            previous_samples=a["passed"],
            current_samples=b["passed"],
            previous_pass=int(first),
            current_pass=int(second),
            joint_pass=int(first and second),
            lost=int(first and not second),
            gained=int(second and not first),
            previous_static=int(a["static"]),
            current_static=int(b["static"]),
            previous_parsed=int(outcome(a["answer"]) == "parsed"),
        )
        totals["current_" + outcome(b["answer"])] += 1
    return totals


def phrases(groups, rows, terms, key):
    original = groups["original_wording"]
    before = rows["original_wording"]
    after = rows[key]
    metrics = Counter()
    for (q, task), (changed, same), a, b in zip(original, groups[key], before, after, strict=True):
        check(task == same and q != changed and a["total"] == b["total"], "not paired")
        x, y = cues(q) & terms, cues(changed) & terms
        sa, sb = a["answer"], b["answer"]
        metrics.update(
            pairs=1,
            original_cues=len(x),
            other_cues=len(y),
            common_cues=len(x & y),
            identical_cues=int(x == y),
            both_static=int(a["static"] and b["static"]),
            both_pass=int(a["passed"] == a["total"] and b["passed"] == b["total"]),
            same_parsed_ast=int(bool(sa and sb and structural(sa)) and structural(sa) == structural(sb)),
        )
    return dict(metrics)


def coverage(questions, terms):
    frequency = Counter()
    for q, _ in questions:
        grams = cues(q)
        common = grams & terms
        frequency.update(cues=len(grams), retained=len(common), empty=int(not common))
    return dict(frequency)


def run():
    torch.set_num_threads(1)
    tasks_now = tasks()
    old, history, _ = verified("ocstudy", "order_concepts_program.json", tasks_now)
    new, recurrent, stamp = verified("program_recall", "program_recall_program.json", tasks_now)
    check(stamp == digest(WEIGHTS), "changed checkpoint")
    terms = set(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["terms"])
    suites = {k: compare(old[k], new[k]) for k in old}
    total = Counter()
    for group in suites.values():
        total.update(group)
    check(total["questions"] == 150 and total["samples"] == 5613, "wrong denominator")
    report = {
        "scope": "Sealed predictions only. Comparison with order_concepts under the same fixed 150 prompts. Does not rerun programs or pool scores. Phrase statistics concern only the current writer.",
        "source": digest(Path(__file__)),
        "recurrent": recurrent,
        "baseline": history,
        "total": dict(total),
        "suites": {k: dict(s) for k, s in suites.items()},
        "coverage": {k: coverage(v, terms) for k, v in tasks_now.items()},
        "matched_wording": {k: phrases(tasks_now, new, terms, k) for k in ("renamed", "rewritten")},
    }
    if REPORT.exists():
        check(json.loads(REPORT.read_bytes()) == report, "comparison changed")
    else:
        with REPORT.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(report["total"], report["matched_wording"], digest(REPORT))


if __name__ == "__main__":
    run()
