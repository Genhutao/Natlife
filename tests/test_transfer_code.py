"""Static tests only. Generated Python is never run by host Python."""

import json
from collections import Counter

from natlife.compositional_trajectory import instructions
from natlife.transfer_code import (
    components,
    contrasts,
    fit_heads,
    revise,
    sites,
)
from natlife.transfer_code import dependencies as sealed_dependencies
from natlife.transfer_code_run import ARMS, PILOT, REPORT, SUITES, tasks, withheld
from natlife.transfer_code_scope import dependencies


def test_free_reads_exclude_nested_bindings():
    assert dependencies("max(hit, key=lambda u: d[u], default=-1)") == {"hit", "d"}
    text = "[d[u] for u in hit]"
    assert dependencies(text) == {"hit", "d"}
    assert dependencies(text) <= sealed_dependencies(text)
    assert dependencies("[x for x in xs if x > threshold]") == {"xs", "threshold"}


def test_roles_are_relative_to_the_active_loop():
    def test_site(a, b):
        source = (
            "def solve(_arg0):\n"
            f"    for {a} in range(len(_arg0)):\n"
            f"        for {b} in range({a}):\n"
            f"            if _arg0[{b}] < _arg0[{a}]:\n"
            "                return True\n"
            "    return False"
        )
        return next(s for s in sites(source) if s.kind == "test")

    one, two = test_site("i", "j"), test_site("p", "q")
    assert one.value == two.value
    assert two.render(one.value).strip() == "if _arg0[q] < _arg0[p]:"


def test_only_independent_contexts_count_as_support():
    def path(op, default):
        return instructions(f"def solve(x):\n    if x {op} 2:\n        return 7\n    return {default}")

    table = {path(op, 0): [op] * 50 for op in ("<", ">")}
    assert not contrasts(0, table)
    table.update({path(op, 1): [op] for op in ("<", ">")})
    assert any(k[1] == "test" for k in contrasts(0, table))


def test_unrelated_index_ranks_cannot_share_a_bridge():
    left = (0, "return", "    return ", "")
    right = (1, "return", "    return ", "")
    cells = {
        left: [{"len(hit)": ["count"], "d[i]": ["score"]}],
        right: [{"len(hit)": ["count"], "d[i][j]": ["cell"]}],
    }
    assert len(list(components(cells))) == 2


def test_cross_graph_decoding_is_the_only_difference():
    source = "def solve(_arg0):\n    if _arg0 < 0:\n        return 1\n    return 0"
    spot = next(s for s in sites(source) if s.kind == "test")
    rows = {
        spot.key(0): [{"_arg0 < 0": ["below zero"], "_arg0 > 0": ["above zero"]}],
        spot.key(1): [{"_arg0 < 0": ["below zero"], "_arg0 == 0": ["exactly zero"]}],
    }
    heads = fit_heads(rows)
    local, before = revise(heads, source, 0, "exactly zero", share=False)
    shared, after = revise(heads, source, 0, "exactly zero", share=True)
    assert "== 0" not in local and "== 0" in shared
    assert before["transfers"] == 0 and after["transfers"] == 1


def test_reserved_membership_and_controls():
    groups = tasks()
    assert set(groups) == set(SUITES) - {"challenge"}
    assert all(len(rows) == SUITES[key][0] for key, rows in groups.items())
    assert all(withheld(t) and t.held_out for _, t in groups["sequence_transfer"])
    assert all(not withheld(t) and t.held_out for _, t in groups["sequence_control"])
    assert Counter(t.family for _, t in groups["sequence_transfer"]).most_common()[0][1] == 8


def test_aggregate_report_and_full_denominators():
    report = json.loads(REPORT.read_text(encoding="utf8"))
    assert report["attempts"] == 1 and not report["complexity_checked"]
    assert report["training"]["full_statements"] - report["training"]["fit_statements"] == 480
    assert report["training"]["full_programs"] - report["training"]["fit_programs"] == 120
    assert set(report["suites"]) == set(SUITES)
    for name, suite in report["suites"].items():
        n, samples = SUITES[name]
        assert tuple(suite["arms"]) == ARMS
        assert suite["arms"]["local"]["imported_expressions"] == 0
        for stats in suite["arms"].values():
            assert stats["questions"] == n and stats["samples"] == samples
            assert sum(stats["status"].values()) == n
            assert stats["question_overlap"] == 0
            assert stats["imports_passed"] <= stats["independent_pass_upper_bound"] <= stats["passed"]
            assert stats["independent_new_shape"] <= stats["independent_pass_upper_bound"]
    assert json.loads(PILOT.read_text(encoding="utf8"))["held"] == 56
