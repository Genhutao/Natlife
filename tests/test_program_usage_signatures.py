"""Training-only source membership, alias handling and evidence tests."""

import json
from hashlib import sha256

import pytest

from natlife import algorithm_lessons, contest_practice, program_reason_course
from natlife import program_usage_signatures as usage
from natlife.program_binder import trace
from natlife.typed_actions import ANY, INT, TEXT

IDENTITY = "def solve(a):\n    return a"
RENAMED = "def solve(x):\n    return x"


def single(rows):
    data, manifest = usage.build(iter(rows))
    assert len(data) == manifest["programs"] == 1
    assert list(data) == [trace(rows[0][1])[0]]
    assert (
        manifest["training"]
        == sha256(json.dumps(rows, ensure_ascii=False).encode("utf8")).hexdigest()
    )
    assert manifest == json.loads(json.dumps(manifest))
    return next(iter(data.values())), manifest


def test_filter_before_witnesses_and_keep_exact_source(monkeypatch):
    called = []

    def examples(source, seed):
        called.append((source, seed))
        return [([[[1, 2]]], [3]), ([[]], [])]

    family = "contest_synthetic"
    monkeypatch.setattr(contest_practice, "_CASES", {IDENTITY: (), RENAMED: ()})
    monkeypatch.setattr(
        contest_practice,
        "_TASKS",
        [(family, (), IDENTITY, ()), (family, (), RENAMED, ())],
    )
    monkeypatch.setattr(contest_practice, "examples", examples)
    rows = [("甲", IDENTITY, family), ("乙", IDENTITY, family)]
    entry, info = single(rows)
    assert called == [(IDENTITY, 412)]
    assert entry.signature == ((usage.PAIRS,), usage.VECTOR)
    assert entry.aliases == info["sources"] == 1
    assert info["methods"] == {"io": 1}
    assert info["rows"] == 2
    assert single([("甲", IDENTITY + "\n", family)])[0].method == "syntax"
    assert single([("甲", IDENTITY, "contest_wrong")])[0].method == "syntax"
    assert called == [(IDENTITY, 412)]


@pytest.mark.parametrize(
    ("stream", "shape"),
    [
        (0, usage.VECTOR),
        (6, usage.MATRIX),
        (7, usage.PAIRS),
        (8, TEXT),
        (10, usage.MATRIX),
        (13, usage.MATRIX),
    ],
)
def test_fit_primitives_without_resampling_or_split_access(monkeypatch, stream, shape):
    plan = next(
        p for p in program_reason_course.plans(False) if p[0] == stream and p[-1] == 3
    )
    source = program_reason_course.teaching_program(plan)

    def forbidden(*args, **kwargs):
        pytest.fail("must not render or resample a course")

    monkeypatch.setattr(program_reason_course, "plans", forbidden)
    monkeypatch.setattr(program_reason_course, "teaching_program", forbidden)
    monkeypatch.setattr(algorithm_lessons, "_catalog", forbidden)
    rows = [("甲", source, "reason_course"), ("乙", source, "rephrase")]
    entry, info = single(rows)
    assert entry.signature == ((shape, INT), usage.VECTOR)
    assert entry.method == "declared"
    assert entry.aliases == 1
    first = single(rows[:1])[1]
    assert first["signatures"] == info["signatures"]
    assert first["training"] != info["training"]


def test_ordered_schedule_without_corpus():
    source = "def solve(a):\n    return sum(w for u, v, w in a)"
    assert single([("甲", source, "ordered")])[0].signature == ((usage.TRIPLES,), INT)
    source = "def solve(a, b):\n    return sum(a) + b"
    assert single([("乙", source, "ordered")])[0].signature == (
        (usage.VECTOR, INT),
        INT,
    )


def test_alias_conflicts_mask_only_disputed_types(monkeypatch):
    third = "def solve(other):\n    return other"
    rows = [
        ("甲", IDENTITY, "first"),
        ("乙", RENAMED, "second"),
        ("丙", third, "third"),
    ]

    def evidence(source, family):
        item = TEXT if source == RENAMED else INT
        return (("list", ("tuple", item, INT)),), INT

    monkeypatch.setattr(usage, "_lesson_examples", evidence)
    a, info = single(rows)
    b, reverse = single(rows[::-1])
    assert a == b
    assert a.aliases == 3
    assert a.ambiguous == ("arg0",)
    assert a.args == (("list", ("tuple", ANY, INT)),)
    assert a.result == INT
    assert info["signatures"] == reverse["signatures"]
    assert info["aliases"] == 2
    assert info["ambiguous"] == 1


def test_strong_evidence_wins_over_weak_alias_and_no_candidate_runs():
    entry, info = single([("甲", IDENTITY, "ordered"), ("乙", RENAMED, "unknown")])
    assert entry.signature == ((usage.VECTOR,), INT)
    assert entry.method == "declared"
    assert not entry.ambiguous
    assert info["aliases"] == 1
    bad = "def solve(a):\n    return 1 // 0"
    rows = [("甲", bad, "unknown"), ("乙", "def other(x):\n    return x", "unknown")]
    entry, info = single(rows)
    assert entry.method == "syntax"
    assert info["skipped"] == 1


def test_malformed_io_arity_is_rejected(monkeypatch):
    monkeypatch.setattr(usage, "_lesson_examples", lambda *args: ((INT, INT), INT))
    with pytest.raises(ValueError, match="arity"):
        usage.build([("甲", IDENTITY, "unknown")])


def test_conflicting_returns_in_a_single_source_are_not_silently_dropped():
    source = "def solve(k):\n    if k:\n        return 1\n    return [1]"
    entry, info = single([("a", source, "unknown")])
    assert entry.result == ANY
    assert entry.ambiguous == ("result",)
    assert info["ambiguous"] == 1


def test_algorithm_group_is_checked_before_any_witness(monkeypatch):
    generated = []
    visited = []

    def source_for(a, b, c, mode):
        index = 3 * (4 * int(a) + 2 * int(b) + int(c)) + mode
        return f"def solve(x):\n    return x + {index}"

    def factory(*spec):
        generated.append(spec)
        return (), source_for(*spec)

    def cases(spec, rng):
        visited.append(spec)
        return [[rng.randrange(10)]]

    def oracle(spec, x):
        return x + spec[-1]

    family = "synthetic"
    monkeypatch.setattr(
        algorithm_lessons, "_FAMILIES", {family: (factory, cases, oracle)}
    )
    groups = {f"def solve(x):\n    return x + {i}": {family} for i in range(24)}
    part = dict(list(groups.items())[1:])
    assert usage._algorithm_signatures(part) == {}
    assert not generated and not visited
    with pytest.raises(ValueError, match="teaching sources"):
        usage._algorithm_signatures({**part, IDENTITY: {family}})
    assert not visited
    observed = usage._algorithm_signatures(groups)
    assert len(observed) == len(visited) == len(groups)
    assert {s for s, _ in observed} == set(groups)
    assert set(observed.values()) == {((INT,), INT)}
