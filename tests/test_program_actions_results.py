"""Post-seal checks of partitions, fresh finite references and published denominators."""

import json
from collections import Counter

from natlife import program_actions_new_cases as fresh
from natlife.compositional_trajectory_windows import split
from natlife.program_actions_run import (
    FAMILIES,
    PILOT,
    REPORT,
    SEEDS,
    SUITES,
    WIDTH,
    groups,
)


def test_paired_wording_uses_identical_held_factors_and_no_shared_text():
    suites = groups()
    assert {name: len(rows) for name, rows in suites.items()} == {
        name: n for name, (n, _) in SUITES.items()
    }
    used = [q for suite in suites.values() for q, _ in suite]
    assert len(set(used)) == len(used) == 108
    assert Counter(t[0] for _, t in suites["whole_family"]) == {
        name: 8 for name in FAMILIES
    }
    specs = [t for _, t in suites["rewritten"]]
    assert specs == [t for _, t in suites["original_wording"]]
    assert set(specs) <= set(split(True))
    assert set(specs).isdisjoint(split(False))
    assert Counter(t.bound for t in specs) == dict.fromkeys(range(4), 3)


def test_fresh_references_small_hand_examples():
    assert fresh.cost([1, 4, 2], 2) == 4
    assert fresh.jumps([0, 9, 0, 9, 0]) == 18
    assert fresh.bounded([5, -2, 5], 3) == 8
    assert fresh.bounded([-8, -3], 1) == -3
    assert fresh.mismatches("aab", "acb") == 3
    assert fresh.ring([6, 0, 0, 7, 4, 0, 1]) == 13
    assert fresh.ring([-1, -2, -3]) == 0
    assert fresh.paths([[0, 1], [1, 0]]) == 2
    assert fresh.paths([[0, 0], [0, 0]]) == 0
    assert fresh.peak([-5, -1, -3]) == -9
    assert fresh.peak([4, 4, 4]) == 0
    assert fresh.count([-1, 0, 1, -1], 1) == 4


def test_generated_reference_examples_are_distinct_and_reversal_invariant():
    oracles = (
        fresh.cost,
        fresh.jumps,
        fresh.bounded,
        fresh.mismatches,
        fresh.ring,
        fresh.paths,
        fresh.peak,
        fresh.count,
    )
    for i, reference in enumerate(oracles):
        cases = fresh.vectors(i, SEEDS["fresh"])
        assert len({repr(x) for x, _ in cases}) == len(cases) == 32
        for args, expected in cases:
            if i == 3:
                reflected = [x[::-1] for x in args]
            elif i == 5:
                reflected = [[row[::-1] for row in args[0][::-1]]]
            else:
                reflected = [args[0][::-1], *args[1:]]
            assert type(expected) is int
            assert expected == reference(*reflected)


def test_published_report_reconciles_all_denominators():
    pilot = json.loads(PILOT.read_text(encoding="utf8"))
    assert set(pilot["trials"]) == {"no_text", "greedy", "search"}
    assert pilot["trials"]["search"]["width"] == WIDTH
    for trial in pilot["trials"].values():
        assert trial["totals"]["questions"] == pilot["held"] == 56
        for key, value in trial["totals"].items():
            assert value == sum(family[key] for family in trial["by_family"].values())
    report = json.loads(REPORT.read_text(encoding="utf8"))
    assert report["attempts"] == 1 and not report["complexity_checked"]
    assert report["pyodide"] == "0.27.7"
    training = report["training"]
    assert training["excluded_families"] == list(FAMILIES)
    assert training["full_programs"] - training["fit_programs"] == 120 + 64
    assert training["full_prompts"] - training["fit_prompts"] == 480 + 256
    architecture = report["architecture"]
    assert architecture["minimum_program_support"] >= 2
    assert architecture["programs"] <= architecture["total_sources"] - sum(
        architecture["rejected"].values()
    )
    assert architecture["prompts"] <= training["fit_prompts"]
    assert set(report["suites"]) == set(SUITES)
    for name, (n, examples) in SUITES.items():
        result = report["suites"][name]
        assert (result["questions"], result["samples"]) == (n, examples)
        assert sum(result["status"].values()) == n
        assert result["passed"] == result["status"].get("small_cases_passed", 0)
        assert result["same_question"] == 0
        assert (
            0
            <= result["independent_new_shape"]
            <= result["independent_pass_upper_bound"]
            <= result["passed"]
        )
        assert (
            result["no_overlap_samples_passed"] <= result["samples_passed"] <= examples
        )
        assert result["static_clean"] <= result["nonempty"] <= n
    assert set(report["suites"]["whole_family"]["by_family"]) == set(FAMILIES)
    assert (
        report["wording_pairs"]["both_independent"]
        <= report["wording_pairs"]["both_passed"]
        <= 12
    )


def test_failure_classification_uses_arity_only_when_a_counterexample_exists():
    from natlife.program_actions_diagnostics import classify

    record = {
        "status": "runtime",
        "answer": "def solve(x):\n    return x[0]",
        "counterexample": {"inputs": [1, 2], "observed": {"error": "TypeError"}},
    }
    assert classify(record) == "missing_formals"
    record["counterexample"]["inputs"] = [0]
    assert classify(record) == "runtime_same_arity"
    record["counterexample"]["inputs"] = []
    assert classify(record) == "excess_formals"
    assert classify({"status": "missing"}) == "missing"
    assert classify({"status": "wrong"}) == "wrong"


def test_published_report_first_error_totals():
    from natlife.continual import digest
    from natlife.program_actions_diagnostics import OUTPUT

    raw = json.loads(REPORT.read_text(encoding="utf8"))
    summary = json.loads(OUTPUT.read_text(encoding="utf8"))
    assert summary["report"] == digest(REPORT)
    assert summary["pilot"] == digest(PILOT)
    for name, record in summary["suites"].items():
        status = raw["suites"][name]["status"]
        counts = record["first_failure_or_pass"]
        assert sum(counts.values()) == SUITES[name][0]
        assert sum(record["same_arity_first_error"].values()) == counts.get(
            "runtime_same_arity", 0
        )
        assert sum(
            counts.get(k, 0)
            for k in ("runtime_same_arity", "missing_formals", "excess_formals")
        ) == status.get("runtime", 0)
        assert (
            record["distinct_nonempty_submissions"] <= raw["suites"][name]["nonempty"]
        )


def test_layout_erases_operations_but_keeps_branch_order_and_nesting():
    from natlife.program_actions_diagnostics import layout

    a = "def solve(a):\n    if a > 2:\n        return a+1\n    return 0"
    b = "def solve(values):\n    if not values:\n        return []\n    return sorted(values)"
    c = "def solve(a):\n    if a > 2:\n        return a+1\n    else:\n        return 0"
    assert layout(a) == layout(b)
    assert layout(a) != layout(c)
