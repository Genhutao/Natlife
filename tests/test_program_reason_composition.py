"""The large course is diagnostic only. Never run generated Python here."""

import pytest

from natlife import program_reason_composition as probe
from natlife.program_reason_course import additions, plans


def test_complete_large_split_and_both_wordings_are_disjoint():
    teaching = set(plans(False))
    texts, reserved = probe.questions(list(additions(False)))
    assert len(teaching) == 1200
    assert len(reserved) == 200
    assert len(set(texts)) == 400
    assert teaching.isdisjoint(reserved)
    for i in range(4):
        assert {p[i] for p in reserved} == {p[i] for p in teaching}


@pytest.mark.parametrize(
    "index,values,expected",
    [
        (0, [1, 2, 3], [1, 2, 3]),
        (1, [1, 2, -3], [1, -5]),
        (2, [1, 2, -3], [1, 3, 0]),
        (3, [4, 2, 4, 4, 2], [1, 1, 2, 3, 2]),
        (4, [1, 2, -3], [3, -1]),
        (5, [1, 2, -3], [1, 2, 2]),
        (6, [[], [5], [-4, 1]], [0, 5, -3]),
        (7, [[0, 0], [-1, 1]], [1, 3]),
        (8, "a猫猫aa", [1, 2, 2]),
        (9, [4, 2, 4, 4, 5], [1, 1, 2, 2, 3]),
        (10, [[1, 1], [1], [], [0]], [1, 3, 0, 0]),
        (11, [1, 3, 3, 1, 3], [0, 0, 1, 3, 2]),
        (12, [4, 2, 4, 2, 2], [-1, 0, -1, 2, 2]),
        (13, [[1], [0, 2], [], [1]], [0, 1, 2, -1]),
    ],
)
def test_independent_observations(index, values, expected):
    assert probe.observe(index, values) == expected


def test_order_filter_before_projection_and_empty_results():
    assert probe.expected((0, 1, 2, 3), [-3, 1, 7], 1) == [3]
    assert probe.expected((0, 3, 3, 4), [-3, 1, 7, 7], 1) == 2
    assert probe.expected((0, 4, 1, 0), [-3, 1, 8], -1) == 10
    for reduction in range(5):
        assert probe.expected((0, 0, 0, reduction), [], 0) == ([] if reduction == 3 else 0)


def test_synthetic_paired_outcomes_and_collision_screen(monkeypatch):
    monkeypatch.setattr(probe, "PAIRS", 2)
    monkeypatch.setattr(probe, "plans", lambda pilot: [(3, 0, 0, 3)])
    # Occurrence counts are nonnegative. Absolute value does not make a
    # different mathematical task, even if the generated trees differ.
    pairs = [(3, 0, 2, 3), (1, 0, 3, 0)]
    suite = probe.problems(["a", "b", "c", "d"], pairs)
    assert [row[3]["collision"] for row in suite] == [True, False, True, False]
    assert suite[0][2] == suite[2][2]
    assert suite[1][2] == suite[3][2]
    assert all(len(row[2]) == probe.CASES for row in suite)


def test_missing_or_changed_seal_never_reaches_oracle(tmp_path, monkeypatch):
    file, receipt, report = (tmp_path / name for name in ("seal", "receipt", "report"))
    monkeypatch.setattr(probe, "artifacts", lambda tag: (file, receipt, report))
    monkeypatch.setattr(probe, "materials", lambda *args: {"mock": True})

    def generate(tag, texts):
        return {
            v: [
                {
                    "question_sha256": probe.fingerprint(q),
                    "answer": "",
                    "diag": {"mode": "program_reason_" + v},
                }
                for q in texts
            ]
            for v in probe.VARIANTS
        }

    monkeypatch.setattr(probe.run, "generate", generate)
    monkeypatch.setattr(probe, "problems", lambda *a: pytest.fail("oracle reached"))
    args = ("fixture", ["a"], {}, [(1, 1, 1, 1)])
    with pytest.raises(FileNotFoundError):
        probe.judge(*args, [])
    probe.seal(*args)
    probe.verify(*args, audit=True)
    with pytest.raises(FileExistsError):
        probe.seal(*args)
    file.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="receipt"):
        probe.judge(*args, [])
