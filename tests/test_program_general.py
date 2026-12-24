"""Checks for the offline transfer experiment. Never execute a submission here."""

import ast
from itertools import product

import pytest
import torch

from natlife import program_general_run as run
from natlife.program_general import Generator, index
from natlife.program_general_course import IGNORE, elementary, lessons
from natlife.program_general_eval import (
    AUTHOR, LABELS, PRODUCTS, by_gains, legal, oracle, paths, payments, questions, vectors,
)
from natlife.program_general_fit import (
    MODEL, REPORT, ROOT, align, gate, sources, training_data,
)
from natlife.program_general_worker import admission


def test_course_and_evaluation_are_disjoint():
    training = list(lessons())
    assert len(training) == len(set(training)) == 11
    assert [f for f in training if f[0]] == [(1, i, 0, 0, 0) for i in range(2)]
    assert all(not (f[2] and f[4]) for f in training)
    assert len(set(PRODUCTS)) == len(PRODUCTS) == 32
    assert {f for f, _ in AUTHOR} < set(PRODUCTS)
    assert len(set(LABELS[:8])) == len(AUTHOR) == 8
    assert len(set(questions())) == len(LABELS) == 40
    for f in PRODUCTS:
        with pytest.raises(ValueError):
            elementary(f)


def test_no_evaluation_dependency_in_training_or_decoding():
    for filename in sources():
        tree = ast.parse((ROOT / filename).read_text(encoding="utf8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
                imports.update(a.name for a in node.names)
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
        assert not any(name.endswith(("program_general_run", "program_general_eval",
                                      "program_general_worker", "wasm_judge",
                                      "code_challenge", "code_oracles")) for name in imports)


def test_unmask_only_missing_coupon_quantity_for_screening():
    records, local, whole = training_data()
    assert len(local) == 4 * len(whole)
    assert sum(v != IGNORE for _, row in local for v in row) == sum(
        v != IGNORE for _, row in whole for v in row)
    assert all((row[3] == IGNORE) == (row[2] == 0) for _, row in whole)
    assert {run.lesson_key(row) for _, row in whole} == set(dict(records))
    with pytest.raises(ValueError, match="unmasked"):
        run.lesson_key((1, 0, 0, 1, 0))
    if REPORT.exists():
        screen = run.screen(questions())
        assert len(screen.exact) == len(records)
        assert all(screen.check("", "", source)["overlap"] for _, source in records)


def test_lexical_intervention_requires_a_fixed_background():
    with pytest.raises(ValueError, match="unsupported"):
        gate([((0, 0), 1), ((1, 1), 2)], [])
    labels = []
    action = gate([((0, 0), 1), ((1, 1), 2), ((1, 0), 2)], labels)
    assert labels[index(action, (0, 1))] == 1
    assert labels[index(action, (1, 0))] == 2
    assert index(action, (2, 0)) is None


def test_alignment_lossless_on_teaching_programs():
    records = [(f, elementary(f)) for f in lessons()]
    slots, vocab, active, symbols = align(records)
    for f, expected in records:
        decoded = "".join(vocab[symbols[index(word, f)]] for flag, word in slots
                          if active[index(flag, f)])
        assert decoded == expected


def test_closed_form_matches_signed_enumeration():
    for weights in product((-5, 0, 4, 9), repeat=3):
        for k, coupon, exact, maximize in product(range(5), (1, 2), range(2), range(2)):
            choice = max if maximize else min
            assert by_gains(weights, k, coupon, exact, maximize) == choice(
                payments(weights, k, coupon, exact), default=None)
    assert list(payments((-5,), 1, 2, True)) == [-3]
    assert list(payments((-5,), 2, 2, True)) == []


def test_oracle_uses_original_weights_and_keeps_parallel_edges():
    routes = tuple(paths([3, [[2, 0, -3], [2, 0, 4], [0, 1, 5]], 2, 1, 1]))
    assert routes == ((-3, 5), (4, 5))
    assert oracle((1, 0, 1, 1, 3), routes, 1) == 4
    assert oracle((1, 0, 1, 1, 4), routes, 1) == -1
    assert legal((), 1) and not legal((), 2) and not legal((), 4)
    assert oracle((1, 0, 2, 0, 1), [()], 2) == 0
    assert oracle((1, 0, 2, 1, 1), [()], 2) == -1


@pytest.fixture(scope="module")
def suite():
    return vectors()


def test_authored_pairs_are_distinguishable_with_identical_inputs(suite):
    assert len(suite) == len(LABELS)
    inputs = [args for args, _ in suite[0]]
    assert len(inputs) == 102
    assert all([x for x, _ in tests] == inputs for tests in suite)
    assert len({tuple(y for _, y in tests) for tests in suite}) == len(PRODUCTS)
    for i, key in enumerate(LABELS[:8]):
        assert suite[i] == suite[len(AUTHOR) + PRODUCTS.index(key)]
        if not i % 2:
            assert sum(a != b for a, b in zip(key, LABELS[i+1], strict=True)) == 1
            assert suite[i] != suite[i+1]


def test_long_layered_inputs_have_known_optima(suite):
    # Each complete path has the same costs. The 5 most expensive segments
    # cost 9 each. The 5 cheapest cost -5 each. No odd costs are adjacent.
    for (_, maximize, coupon, _, mode), tests in zip(LABELS, suite, strict=True):
        difference = ((-45, -25), (25, 10))[maximize][coupon-1]
        assert tests[-2][1] == (-1 if mode == 1 else 525 + difference)
        assert tests[-1][1] == (-1 if mode == 2 else 534 + difference)


def test_strict_admission_checks_shape_without_running_code():
    assert all(admission(elementary(f)) == "requires_judge" for f in lessons())
    assert admission("") == "missing"
    assert admission("def solve(x):\n    return x") != "requires_judge"
    assert admission("def solve(n, edges, s, t, k):\n    import math\n    return 0") != "requires_judge"


def test_screening_excludes_overlap_and_nonpassing_records():
    row = dict(status="small_cases_passed", static=True, origin=dict(overlap=False),
               answer=elementary(next(lessons())))
    assert run.passing(row)
    assert not run.passing(dict(row, status="timeout"))
    assert not run.passing(dict(row, origin=dict(overlap=True)))
    assert not run.passing(dict(row, static=False))
    assert not run.passing(dict(row, answer=""))


def test_local_checkpoint_reconstructs_without_renderer(monkeypatch):
    if not MODEL.exists():
        pytest.skip("requires fitted local checkpoint")
    assert run.digest(MODEL) == run.load(REPORT)["weights"]
    data = torch.load(MODEL, map_location="cpu", weights_only=True)
    assert set(data) == {"aligned", "suffix", "local", "whole"}
    targets = [(f, elementary(f)) for f in lessons()]
    monkeypatch.setattr("natlife.program_general_course.elementary", None)
    monkeypatch.setattr("natlife.program_general_fit.elementary", None)
    for branch in ("local", "suffix"):
        model = Generator(data, branch)
        assert all(model.decode(f) == source for f, source in targets)


def test_preserved_first_seal_rejects_submission_changes():
    if not run.FIRST_SEAL.exists() or not run.SEAL.exists():
        pytest.skip("requires both local seals from the interrupted run")
    frozen = run.load(run.SEAL)
    run.check_first(frozen["manifest"], frozen["answers"])
    frozen["answers"]["local"][0]["answer"] += " "
    with pytest.raises(ValueError, match="initial submissions differ"):
        run.check_first(frozen["manifest"], frozen["answers"])


def test_counterexample_requires_a_real_discrepancy():
    from natlife.program_general_review import check_counterexample

    args = [1, [], 0, 0, 0]
    tests = [(args, 0)]
    case = dict(inputs=args, expected=0, observed=dict(value=0))
    row = dict(status="wrong", total=1, passed=0, counterexample=case)
    with pytest.raises(ValueError, match="matches reference"):
        check_counterexample(row, tests)
    case["observed"]["value"] = False
    check_counterexample(row, tests)  # bool and int are not interchangeable here.
    case["expected"] = 1
    with pytest.raises(ValueError, match="unknown case"):
        check_counterexample(row, tests)


def test_independent_recount_and_graph_evidence():
    from natlife.program_general_review import review

    if not all(p.exists() for p in (MODEL, run.SEAL, run.REPORT)):
        pytest.skip("requires complete local judgments")
    result = review()
    report = run.load(run.REPORT)
    assert sum(result["unique_status"].values()) == report["distinct_jobs"]
    for reader in ("local", "whole"):
        for group in ("other_author", "recombined"):
            assert result["graph"][reader][group]["predicted_dag"] == (
                report["groups"][group][reader]["by_axis"]["acyclic_signed"])
