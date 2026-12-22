"""Pure syntax and numerical checks, without executing generated functions."""

import json

import pytest
import torch

from natlife.program_actions import encode
from natlife.typed_actions import (
    ANY,
    INT,
    TEXT,
    Trace,
    fit_penalty,
    risk,
    signature_examples,
)
from natlife.typed_actions_calibrate import PILOT
from natlife.typed_actions_develop import REPORT as DEV
from natlife.typed_actions_fit import choose, failures
from natlife.typed_actions_model import basis, declaration, sharpen
from natlife.typed_actions_run import compare


def test_shapes_preserve_empty_outer_rows_but_infer_fixed_products():
    samples = [([2, []], -1), ([3, [[0, 1, 4], [1, 2, 2]]], 6)]
    args, ret = signature_examples(samples)
    assert args == (INT, ("list", ("tuple", INT, INT, INT)))
    assert ret == INT
    assert signature_examples([([[]], "")]) == ((("list", ANY),), TEXT)


def test_cross_statement_element_shapes_and_scoped_comprehensions():
    source = """def solve(xs):
    records=[]
    for i,x in enumerate(xs):
        records.append((x,i))
    total=0
    for a,b in records:
        total += a[b]
    return total
"""
    audit = Trace(source, (("list", INT),), INT)
    assert audit.bad["indexable"] == 1
    assert audit.bad["unpack"] == 0
    assert audit.env["records"] == ("list", ("tuple", INT, INT))
    other = Trace("def solve(a):\n    return [a for a in a]", (("list", INT),))
    assert other.env == {"a": ("list", INT)}


def test_rebind_changes_only_a_bad_load_and_keeps_scope():
    audit = Trace("def solve(a, i):\n    return a[a]", (("list", INT), INT), INT)
    assert audit.bad["index"] == 1
    proposed = list(audit.repairs())
    assert proposed == [encode("def solve(items, k):\n    return items[k]")[0]]
    fixed = Trace(proposed[0], (("list", INT), INT), INT)
    assert fixed.bad["index"] == 0


@pytest.mark.parametrize(
    "source,problem",
    [
        ("def solve(x):\n    n=len(x)\n    return n[0]", "indexable"),
        ("def solve(x):\n    n=len(x)\n    n.append(2)\n    return n", "method"),
        ("def solve(x):\n    a,b,c=(1,2)\n    return a", "unpack"),
        ("def solve(x):\n    return x[0] // 0", "zero"),
        ("def solve(x):\n    return x[x]", "index"),
        ("def solve(x):\n    return list(range(x))", "numeric"),
    ],
)
def test_obvious_type_conflicts(source, problem):
    assert Trace(source, (("list", INT),)).bad[problem] >= 1


def test_pairwise_cost_targets_runtime_and_not_just_changed_answers():
    tests = [([[4, 2], 1], 2)]
    rows = [
        {"answer": "def solve(a,i):\n    return a[i]", "status": "small_cases_passed"},
        {"answer": "def solve(a,i):\n    return a[a]", "status": "runtime"},
        {"answer": "def solve(a,i):\n    return a[i]", "status": "small_cases_passed"},
        {"answer": "def solve(a,i):\n    return a[0]", "status": "wrong"},
    ]
    weights, stats = fit_penalty(rows, [("", "", tests, {})] * 4)
    assert stats["new_runtime_failures"] == stats["flagged_runtime"] == 1
    assert stats["flagged_other"] == 0
    first, second = [Trace(r["answer"], (("list", INT), INT), INT) for r in rows[:2]]
    assert risk(second, weights) > risk(first, weights)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("实现solve（items，k）", ("items", "k")),
        ("solve(a, a)", ()),
        ("solve(left, right, steps)", ("left", "right", "steps")),
        ("resolve(x)", ()),
        ("按题意输出", ()),
    ],
)
def test_declared_signature_is_a_constraint_only_if_valid(text, expected):
    assert declaration(text) == expected


def test_coherence_projection_has_no_training_row_index():
    sample = torch.tensor(
        [[1.0, 0.0, 2.0], [0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 1.0, 0.0]]
    )
    scale, modes = basis(sample)
    assert modes.shape == (2, 3)
    response = sharpen(
        torch.tensor([[1.0, 0.0, 0.0]]), {"scale": scale, "basis": modes}
    )
    assert response[0, 2] > response[0, 1]


def test_development_improves_real_execution_without_suppressing_submissions():
    dev = json.loads(DEV.read_text(encoding="utf8"))
    calibration = json.loads(PILOT.read_text(encoding="utf8"))
    for item in dev["arms"].values():
        assert item["all"]["nonempty"] == item["all"]["questions"] == 24
    control = calibration["control"]
    formal = calibration["formal"]["all"]
    assert control == dev["arms"]["previous"]["all"]
    assert failures(formal) < failures(control)
    assert formal["passed"] >= control["passed"]
    assert formal["nonempty"] >= control["nonempty"]
    assert choose() == "formal"


def test_timeout_or_missing_is_not_a_runtime_recovery():
    before = {
        "question_sha256": "same",
        "total": 5,
        "status": "runtime",
        "submission": "src1",
    }
    after = dict(before, status="missing", submission="src2")
    assert compare([before], [after])["runtime_to_completed"] == 0
    after["status"] = "wrong"
    assert compare([before], [after])["runtime_to_completed"] == 1
    after["question_sha256"] = "different"
    with pytest.raises(ValueError, match="different questions"):
        compare([before], [after])
