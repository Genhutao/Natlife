"""Post-seal failure attribution from the existing records. No execution or tuning."""

import ast
import json
from collections import Counter

from .compositional_trajectory_run import ROOT, check
from .compositional_trajectory_transfer import records
from .continual import digest
from .induction_eval import commit
from .program_actions_run import DETAIL, PILOT, REPORT, SEAL, SUITES, hashed
from .program_provenance import fingerprint, known

OUTPUT = ROOT / "results/program_actions_diagnostics.json"


def classify(row):
    """Only the judge's first counterexample is available for a failing program."""
    status = row["status"]
    if status != "runtime":
        return status
    observed = row["counterexample"]
    node = ast.parse(row["answer"]).body[0]
    check(
        isinstance(node, ast.FunctionDef) and node.name == "solve",
        "missing submitted function",
    )
    formal = node.args
    check(
        not (
            formal.vararg
            or formal.defaults
            or formal.kwarg
            or formal.kwonlyargs
            or formal.posonlyargs
        ),
        "not a fixed positional signature",
    )
    difference = len(formal.args) - len(observed["inputs"])
    if difference:
        check(
            observed["observed"].get("error") == "TypeError",
            "inconsistent argument count verdict",
        )
        return "excess_formals" if difference > 0 else "missing_formals"
    return "runtime_same_arity"


def layout(source):
    """Coarse ordered statement nesting, erasing every expression and identifier."""

    def block(nodes):
        return tuple(
            (
                type(n).__name__,
                block(getattr(n, "body", ())),
                block(getattr(n, "orelse", ())),
            )
            for n in nodes
        )

    return block(ast.parse(source).body)


def describe(rows, controls):
    reasons = Counter()
    failures = Counter()
    distinct = set()
    unseen = 0
    independent_unseen_passes = 0
    for row in rows:
        reason = classify(row)
        reasons[reason] += 1
        if reason == "runtime_same_arity":
            failures[row["counterexample"]["observed"]["error"]] += 1
        if row["answer"]:
            distinct.add(row["submission"])
            if layout(row["answer"]) not in controls:
                unseen += 1
                independent_unseen_passes += int(
                    reason == "small_cases_passed" and not row["origin"]["overlap"]
                )
    return {
        "questions": len(rows),
        "distinct_nonempty_submissions": len(distinct),
        "unseen_statement_layout": unseen,
        "independent_passes_unseen_statement_layout": independent_unseen_passes,
        "static_clean_runtime_failures": sum(
            r["static"] and r["status"] == "runtime" for r in rows
        ),
        "first_failure_or_pass": reasons,
        "same_arity_first_error": failures,
    }


def summarize():
    report = json.loads(REPORT.read_text(encoding="utf8"))
    detail = json.loads(DETAIL.read_text(encoding="utf8"))
    frozen = json.loads(SEAL.read_text(encoding="utf8"))
    check(digest(DETAIL) == report["details"], "verdict file changed")
    check(digest(SEAL) == detail["seal"] == report["seal"], "seal changed")
    check(
        tuple(report["suites"])
        == tuple(detail["suites"])
        == tuple(frozen["frozen"])
        == tuple(SUITES),
        "wrong suites",
    )
    full = records(list(known("n1_duplex")))
    check(
        hashed(full) == report["training"]["historical_and_courses"],
        "changed full training screen",
    )
    controls = {layout(source) for source in {s for _, s, _ in full}}
    output = {
        "protocol": "Only the first reported counterexample is classified. Same arity does not imply correct types. "
        "Statement layouts retain only ordered statement kinds and nested bodies. No submitted code was rerun.",
        "training_layouts": len(controls),
        "report": digest(REPORT),
        "pilot": digest(PILOT),
        "source": digest(ROOT / "program_actions_diagnostics.py"),
        "suites": {},
    }
    for name, rows in detail["suites"].items():
        check(len(rows) == SUITES[name][0], "missing submissions")
        expected = report["suites"][name]
        check(
            Counter(row["status"] for row in rows) == expected["status"], "status drift"
        )
        for entry, row in zip(frozen["frozen"][name], rows, strict=True):
            check(
                all(row[k] == v for k, v in entry.items())
                and row["submission"] == fingerprint(entry["answer"]),
                "submission changed",
            )
        output["suites"][name] = describe(rows, controls)
    if OUTPUT.exists():
        check(
            json.loads(OUTPUT.read_text(encoding="utf8")) == output,
            "diagnostic archive changed",
        )
        print("verified", digest(OUTPUT))
    else:
        print("diagnostics", commit(OUTPUT, output))


if __name__ == "__main__":
    summarize()
