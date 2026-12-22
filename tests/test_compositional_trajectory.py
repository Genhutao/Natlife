"""Guard train/test boundaries and compositional behavior; no program executes here."""

import json
from itertools import combinations
from pathlib import Path

import pytest
import torch

from natlife import compositional_stage_course as course
from natlife import compositional_trajectory_windows as windows
from natlife.compositional_trajectory import decode, induce, instructions, supported
from natlife.compositional_trajectory_run import summary
from natlife.compositional_trajectory_transfer import mutual
from natlife.compositional_trajectory_verify import batch
from natlife.program_provenance import Provenance, fingerprint, structural


def test_split_never_teaches_a_crossed_program():
    teach = set(course.split(False))
    hold = set(course.split(True))
    assert len(teach) == 288 and len(hold) == 96
    assert teach.isdisjoint(hold)
    assert len({structural(course.training_source(t)) for t in teach}) == 288
    for x, y in combinations(range(5), 2):
        assert {(t[x], t[y]) for t in teach} == {(t[x], t[y]) for t in hold}
    for t in hold:
        with pytest.raises(ValueError):
            course.training_source(t)
    assert not {q for t in hold for q in course.statements(t)} & {q for q, _, _ in course.training()}


def test_brute_force_negative_ties_empty_and_unreachable():
    spec = course.Spec(2, 0, 0, 1, 2)
    args = [3, [[0, 1, -4], [1, 2, 1], [0, 2, -3]]]
    assert course.value(spec, args) == [-3, 2]
    assert course.value(spec, [1, []]) == [0, 1]
    assert course.value(spec, [2, []]) == [-1, 0]
    assert course.value(course.Spec(1, 0, 3, 0, 2), [[4, 4, 4], 2]) == [2, 2]
    assert course.value(course.Spec(3, 1, 3, 0, 2), ["xxyx", 2]) == [3, 1]
    assert course.value(course.Spec(0, 1, 0, 1, 2), [[2, 1, 0], 2]) == [-1, 0]


def test_wasm_batch_keeps_distinct_arguments_and_expected_values():
    rows = [
        ("def solve(a):\n    return a", (), [([3], 3)]),
        ("def solve(a,b):\n    return a+b", (), [([4, 2], 6)]),
    ]
    src, args, values = batch(rows)
    assert src.count("def solve(") == 1 and "teacher_1" in src
    assert args == [[0, 3], [1, 4, 2]] and values == [3, 6]
    with pytest.raises(ValueError):
        batch([("def other(): pass", (), [])])


def test_learning_a_new_path_from_disjoint_local_arms():
    def program(a, b):
        return f"def solve(x):\n    y = x + {a}\n    z = y * y\n    return z - {b}"

    observed = {(a, b) for a in range(3) for b in range(3)} - {(1, 1)}
    table = {instructions(program(a, b)): [f"加{a}平方再减{b}"] for a, b in observed}
    graph, _, n = induce(table)
    assert n == len(observed)
    target = program(1, 1)
    ideal = {s for s, _ in instructions(target)}
    signals = [float(line in ideal) for line in graph["names"]]
    constrained, _ = decode(graph, signals)
    # An unobserved pair is forbidden by this first-version agreement model.
    assert structural(constrained) != structural(target)
    answer, _ = decode(mutual(graph), signals)
    assert structural(answer) == structural(target)
    assert instructions(answer) not in table
    assert torch.isfinite(graph["emission"]["coeff"]).all()


def test_repeated_instructions_use_reverse_occurrence():
    repeated = instructions("def solve(a):\n    a += 1\n    a += 1\n    return a")
    short = instructions("def solve(a):\n    a += 1\n    return a")
    assert repeated[1][1] == 2 and repeated[-2] == short[-2]
    assert supported({repeated: [], short: []}) == {}
    with pytest.raises(ValueError):
        supported({repeated: []}, minimum=1)


def test_repeated_ast_never_counts_as_an_independent_solution():
    original = "def solve(x):\n    return x + 1"
    copy = "def solve(arg):\n    return arg + 1"
    screen = Provenance([("teaching", original, "toy")])
    origin = screen.check("new", "new", copy)
    assert origin["structure"] and not origin["exact"]
    row = dict(
        origin=origin,
        answer=copy,
        submission=fingerprint(copy),
        status="small_cases_passed",
        passed=1,
        total=1,
        diag=dict(graph=0),
    )
    stats = summary([row], 1, 1, set())
    assert stats["passed"] == 1 and stats["independent_pass_upper_bound"] == 0
    assert stats["independent_new_shape"] == 0


def test_nonlocal_pair_withheld_across_all_metrics():
    train = set(windows.split(False))
    held = set(windows.split(True))
    assert len(train) == 144 and len(held) == 48
    assert not {(s.bound, s.output) for s in train} & {(s.bound, s.output) for s in held}
    assert {s.bound for s in train} == {s.bound for s in held} == set(range(4))
    assert {s.output for s in train} == {s.output for s in held} == set(range(4))
    assert len({structural(windows.teaching_source(s)) for s in train}) == 144
    assert not {q for t in held for q in windows.descriptions(t)} & {q for q, _, _ in windows.rows()}
    for spec in held:
        with pytest.raises(ValueError):
            windows.teaching_source(spec)


def test_reference_window_distinguishes_tied_extrema_from_counts():
    args = [[1, 2, 1], 1]
    assert windows.reference(windows.Spec(0, 0, 0, 0), args) == 1
    assert windows.reference(windows.Spec(0, 0, 0, 3), args) == 3
    assert windows.reference(windows.Spec(0, 1, 0, 1), args) == 6
    assert windows.reference(windows.Spec(0, 1, 0, 2), args) == 10
    assert windows.reference(windows.Spec(1, 1, 0, 0), args) == 3
    assert windows.reference(windows.Spec(2, 1, 0, 1), [[], 2]) == 0
    assert windows.reference(windows.Spec(4, 0, 0, 3), [[0, 0, 0], 2]) == 2


def test_mutual_retains_true_pairs_without_mutating_strict_arm():
    learned = dict(required=[0b011, 0b011, 0b111], excluded=[0, 0, 0b1000])
    relaxed = mutual(learned)
    assert relaxed["required"] == [0b011, 0b011, 0b100]
    assert relaxed["excluded"] == [0, 0, 0]
    assert learned["required"][-1] == 0b111 and learned["excluded"][-1] == 0b1000


@pytest.mark.parametrize(
    "filename,arms,group,n,cases",
    [
        ("compositional_trajectory.json", {"historical", "expanded"}, "course", 96, 2304),
        ("compositional_trajectory_transfer.json", {"strict", "mutual"}, "windows", 48, 1728),
    ],
)
def test_published_manifests_are_aggregate_only(filename, arms, group, n, cases):
    path = Path(__file__).resolve().parents[1] / "natlife" / "results" / filename
    report = json.loads(path.read_text(encoding="utf8"))
    assert report["attempts"] == 1 and not report["complexity_checked"]
    assert report["pyodide"] == "0.27.7" and len(report["seal"]) == 64
    assert set(report["arms"]) == arms
    for branch in report["arms"].values():
        for name, count, vectors in (("challenge", 20, 1373), (group, n, cases)):
            stats = branch[name]
            assert stats["questions"] == count and stats["samples"] == vectors
            assert sum(stats["status"].values()) == count
            assert stats["passed"] == stats["status"].get("small_cases_passed", 0)
            assert stats["no_overlap_programs"] <= count - stats["structural_training_match"]
            assert stats["no_overlap_samples_passed"] <= stats["samples_passed"] <= vectors
            assert stats["independent_new_shape"] <= stats["independent_pass_upper_bound"]
            assert stats["independent_pass_upper_bound"] <= min(
                stats["passed"], stats["no_overlap_programs"]
            )

    stack = [report]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            assert (
                not {"answers", "answer", "cases", "submissions", "prompt", "counterexample"}
                & node.keys()
            )
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
