"""Post-seal-only checks. No submitted code is executed here."""

import json
from collections import Counter

from natlife.continual import digest
from natlife.program_actions_run import REPORT as PREVIOUS
from natlife.typed_actions_develop import REPORT as DEV
from natlife.typed_actions_reference import (
    adjacent,
    alternate,
    equal_ends,
    examples,
    parity,
    separated,
    turns,
)
from natlife.typed_actions_run import CHUNKS, COUNTS, REPORT, SEED, tasks
from natlife.typed_actions_signal import OUT


def test_distinct_prompt_groups_and_shared_window_semantics():
    groups = tasks()
    assert len({q for items in groups.values() for q, _ in items}) == 126
    assert Counter(key for group in CHUNKS for key in group) == dict.fromkeys(COUNTS, 1)
    assert {name: len(items) for name, items in groups.items()} == {
        k: n for k, (n, _) in COUNTS.items()
    }
    specs = [
        [t for _, t in groups[k]] for k in ("original_wording", "rewritten", "renamed")
    ]
    assert specs[0] == specs[1] == specs[2]


def test_small_rule_examples_and_singleton_boundaries():
    assert alternate([], 0) == 0
    assert alternate([-3, -5, -2], 2) == 2
    assert equal_ends([2, -3, 2, 2]) == 3
    assert equal_ends([-1, -1]) == 0
    assert turns([[2, 4], [1, 3]], 7) == 13
    assert turns([[5]], 12) == 5
    assert separated("aaaa", "aa") == 3
    assert separated("", "") == 1
    assert adjacent([1, 6, 3, 2, 8]) == 11
    assert adjacent([4]) == 0
    assert parity(1, []) == 0
    assert parity(3, [[0, 1, 2], [1, 2, 2]]) == -1
    assert parity(3, [[0, 1, 2], [1, 2, 5], [0, 2, 9]]) == 7


def test_each_new_rule_has_unique_vectors_and_an_independent_symmetry():
    for i in range(6):
        tests = examples(i, SEED)
        assert len({repr(args) for args, _ in tests}) == len(tests) == 24
        for args, result in tests:
            if i == 0:
                a, k = args
                transformed = alternate([x if k % 2 else -x for x in reversed(a)], k)
            elif i == 1:
                transformed = equal_ends(args[0][::-1])
            elif i == 2:
                g, k = args
                transformed = turns(list(zip(*g, strict=True)), k)
            elif i == 3:
                s, t = args
                transformed = separated(s[::-1], t[::-1])
            elif i == 4:
                transformed = adjacent(args[0][::-1])
            else:
                n, edges = args
                transformed = parity(
                    n, [(n - v - 1, n - u - 1, w) for u, v, w in edges]
                )
            assert type(result) is int and result == transformed


def test_training_only_intervention_reports_reconcile():
    saved = json.loads(OUT.read_text(encoding="utf8"))
    assert saved["development"] == digest(DEV)
    assert saved["originals"] == {"small_cases_passed": 24}
    folds = saved["leave_one_pair_out"]
    assert sum(folds.values()) == sum(saved["mutations"].values()) == 24
    assert folds["detected"] + folds["missed"] == saved["mutations"]["runtime"]


def test_published_final_report_holds_denominators_and_prior_pair_counts():
    report = json.loads(REPORT.read_text(encoding="utf8"))
    previous = json.loads(PREVIOUS.read_text(encoding="utf8"))
    assert report["prior_report"] == digest(PREVIOUS)
    assert (
        report["attempts"] == 1
        and not report["complexity_checked"]
        and report["pyodide"] == "0.27.7"
    )
    assert set(report["paired_changes"]) == set(previous["suites"])
    assert set(report["suites"]) == set(COUNTS)
    for key, (n, m) in COUNTS.items():
        item = report["suites"][key]
        assert item["questions"] == n and item["samples"] == m
        assert (
            sum(item["status"].values())
            == sum(item["first_failure_or_pass"].values())
            == n
        )
        assert (
            0
            <= item["independent_passes_unseen_statement_layout"]
            <= item["independent_pass_upper_bound"]
            <= item["passed"]
        )
        assert item["passed"] == item["status"].get("small_cases_passed", 0)
        assert item["actual_arity_match"] <= item["nonempty"] <= n
        assert item["same_question"] == 0
        if key in previous["suites"]:
            prior = previous["suites"][key]
            comparison = report["paired_changes"][key]
            assert comparison["prior_runtime"] == prior["status"].get("runtime", 0)
            assert (
                item["passed"] - prior["passed"]
                == comparison["won_whole"] - comparison["lost_whole"]
            )
    assert report["wording_triples"]["all_independent"] <= min(
        report["suites"][k]["independent_pass_upper_bound"]
        for k in ("original_wording", "rewritten", "renamed")
    )


def test_correction_by_a_recalled_answer_cannot_be_described_as_new():
    from natlife.typed_actions_audit import panels

    first = {
        "status": "runtime",
        "answer": "proposal",
        "passed": 0,
        "total": 4,
        "origin": {"overlap": False},
        "question_sha256": "same",
    }
    after = {**first, "status": "wrong", "passed": 1, "origin": {"overlap": True}}
    fixed = {**after, "origin": {"overlap": False}}
    empty = {**first, "answer": "", "status": "missing"}
    compared = panels([first, first, empty], [after, fixed, fixed])
    assert compared["all"]["runtime_to_returned"] == 2
    assert compared["new_answer_matched"]["runtime_to_returned"] == 1
    assert compared["neither_matched"]["questions"] == 2
    assert compared["neither_matched_both_nonempty"]["questions"] == 1
    assert compared["neither_matched_both_nonempty"]["new"]["passed"] == 0


def test_published_final_report_paired_panels_are_subsets():
    from natlife.typed_actions_audit import OUTPUT

    audit = json.loads(OUTPUT.read_text(encoding="utf8"))
    summary = json.loads(REPORT.read_text(encoding="utf8"))
    assert audit["current"] == digest(REPORT) and audit["prior"] == digest(PREVIOUS)
    for name, items in audit["panels"].items():
        all_rows = items["all"]
        strict = items["neither_matched_both_nonempty"]
        assert (
            strict["questions"]
            <= items["neither_matched"]["questions"]
            <= all_rows["questions"]
        )
        assert strict["old"]["matched"] == strict["new"]["matched"] == 0
        assert (
            strict["old"]["nonempty"]
            == strict["new"]["nonempty"]
            == strict["questions"]
        )
        assert all_rows["questions"] == summary["suites"][name]["questions"]
        assert (
            all_rows["new"]["samples_passed"]
            == summary["suites"][name]["samples_passed"]
        )
        assert (
            all_rows["runtime_to_returned"]
            == summary["paired_changes"][name]["runtime_to_completed"]
        )
