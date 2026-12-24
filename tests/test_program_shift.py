"""Isolation, bounded-walk semantics and single-generation audit."""

import ast
from collections import Counter

import pytest

from natlife import program_shift_run as run
from natlife.continual import digest
from natlife.program_general_course import IGNORE
from natlife.program_semantic_fit import ROOT, stamped
from natlife.program_shift_course import DIMS, records
from natlife.program_shift_eval import enumerate_walks, vector_bank
from natlife.program_shift_fit import MODEL, REPORT, sources
from natlife.program_shift_lessons import lessons


def test_frozen_items_and_no_training_assignment():
    assert digest(ROOT / "program_shift_blind.py") == run.BLIND_SHA
    assert digest(ROOT / "program_shift_eval.py") == run.EVAL_SHA
    labels, texts, bounds = run.group_data()
    assert len(labels) == len(texts) == 136
    assert bounds["blind_dag"] == (0, 32)
    assert bounds["blind_bounded"] == (32, 64)
    assert labels[32:64] == [(2, *x[1:]) for x in labels[:32]]
    assert set(labels[:32]) == set(run.protocol.PRODUCTS)
    assert len(set(labels)) == 64
    material = list(records())
    assert len(material) == 13
    assert not set(labels).intersection(dict(material))
    assert [f for f, _ in material if f[0] == 2] == [(2, 0, 0, 0, 0), (2, 1, 0, 0, 0)]
    assert all(not (f[0] and (f[2] or f[4])) and not (f[2] and f[4]) for f, _ in material)


def test_endpoint_revisits_and_signed_self_loops():
    assert list(enumerate_walks([1, [[0, 0, 1]], 0, 0, 1])) == [()]
    edges = [[0, 1, 5], [1, 1, -2], [1, 2, 1], [2, 1, 1]]
    paths = list(enumerate_walks([4, edges, 0, 1, 0]))
    assert Counter(paths) == Counter([(5,), (5, -2), (5, -2, -2), (5, 1, 1)])
    assert list(enumerate_walks([3, [[0, 0, 0]], 0, 1, 1])) == []


def test_capped_suite_distinguishes_all_options():
    bank = vector_bank()
    assert len(bank) == 64
    for graph in (1, 2):
        items = [tests for f, tests in bank.items() if f[0] == graph]
        assert len(items) == 32
        assert {len(v) for v in items} == {102}
        assert len({tuple(y for _, y in v) for v in items}) == 32
        assert len({stamped([x for x, _ in tests]) for tests in items}) == 1


def test_local_labels_and_fit_manifest():
    fit = run.protocol.load(REPORT)
    items = lessons()
    assert fit["source"] == sources()
    assert fit["text"] == stamped(items)
    assert fit["program_sha256"] == stamped(list(records()))
    assert len(items) == fit["language"]["rows"] == 33900
    assert sum(t != IGNORE for _, f in items for t in f) == fit["language"]["labels"] == 37700
    for q, f in items:
        assert "def solve" not in q
        assert all(x == IGNORE or 0 <= x < width for x, width in zip(f, DIMS, strict=True))
        assert tuple(i for i, t in enumerate(f) if t != IGNORE) in ((0,), (1,), (2,), (3,), (2, 3), (4,))
    for name in ("program_shift_course.py", "program_shift_fit.py", "program_shift_lessons.py"):
        tree = ast.parse((ROOT / name).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                for x in (getattr(node, "module", "") or "", *(a.name for a in node.names)):
                    assert not x.endswith(
                        (
                            "_blind",
                            "_eval",
                            "_run",
                            "_worker",
                            "code_challenge",
                            "code_oracles",
                            "wasm_judge",
                        )
                    )


def test_replay_all_candidates_and_verify_writer_control():
    if not all(p.exists() for p in (MODEL, run.PAIRED, run.SEAL, run.RECEIPT)):
        pytest.skip("requires local checkpoints and seal")
    receipt = run.protocol.load(run.RECEIPT)
    sealed = run.protocol.load(run.SEAL)
    assert receipt["seal"] == digest(run.SEAL)
    assert receipt["manifest"] == stamped(sealed["manifest"])
    assert sealed["manifest"]["training"] == digest(REPORT)
    assert sealed["manifest"]["weights"] == digest(MODEL)
    assert sealed["manifest"]["execution"] == digest(ROOT / "program_shift_run.py")
    assert run.generate(run.group_data()[1]) == sealed["outputs"]


def test_public_execution_totals():
    if not run.REPORT.exists():
        pytest.skip("offline execution report unavailable")
    report = run.protocol.load(run.REPORT)
    assert report["attempts"] == 1
    assert report["complexity_checked"] is False
    assert report["manifest"]["training"] == digest(REPORT)
    assert report["manifest"]["execution"] == digest(ROOT / "program_shift_run.py")
    _, _, bounds = run.group_data()
    for name, branches in report["groups"].items():
        start, end = bounds[name]
        for row in branches.values():
            assert row["items"] == end - start
            assert row["cases"] == 102 * row["items"]
            assert sum(row["status"].values()) == row["items"]
            assert len(row["failures"]) + row["screened"] == row["items"]
    for row in report["blind_pairs"].values():
        assert row["both"] + row["neither"] + row["dag_only"] + row["bounded_only"] == row["pairs"] == 32
