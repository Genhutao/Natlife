"""Check the isolation and audit records without executing any generated code."""

import ast
from collections import Counter
from random import Random

import pytest

from natlife import program_paired_run as run
from natlife.continual import digest
from natlife.program_paired_fit import (
    IGNORE,
    MODEL,
    PARENT,
    REPORT,
    WIDTHS,
    groups,
    metadata,
    teaching,
)
from natlife.program_semantic_fit import ROOT, stamped


def test_unchanged_surroundings_and_balanced_fields():
    r = Random(9472)
    for _ in range(30):
        lessons = list(groups(r))
        assert [keys for keys, group in lessons] == [(0,), (1,), (2, 3), (4,)]
        for (axes, group), n in zip(lessons, (2, 2, 5, 5), strict=True):
            assert len(group) == n
            values = [v for _, v in group]
            if axes == (2, 3):
                assert values == [(0, IGNORE), (1, 0), (1, 1), (2, 0), (2, 1)]
            else:
                assert values == [(i,) for i in range(n)]


def test_no_cross_axis_answer_labels_or_implementations():
    rows = teaching(20)
    assert rows == teaching(20)
    assert len(rows) == 280
    count = Counter()
    for q, y in rows:
        assert q and "def " not in q and "return " not in q
        mask = tuple(i for i, v in enumerate(y) if v != IGNORE)
        count[mask] += 1
        for i, v in enumerate(y):
            assert v == IGNORE or 0 <= v < WIDTHS[i]
        if 2 in mask:
            assert (y[2] == 0) == (y[3] == IGNORE)
    assert count == {(0,): 40, (1,): 40, (2,): 20, (2, 3): 80, (4,): 100}


def test_isolation():
    for f in metadata():
        tree = ast.parse((ROOT / f).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                # The legacy report helper lazily imports only the atomic
                # JSON writer. Reject imports of any cases or judge symbols.
                if isinstance(node, ast.ImportFrom) and node.module == "induction_eval":
                    assert f == "program_semantic_fit.py"
                    assert [(x.name, x.asname) for x in node.names] == [("commit", None)]
                    continue
                for name in [getattr(node, "module", "") or "", *(s.name for s in node.names)]:
                    assert not name.endswith(
                        ("_run", "_eval", "_worker", "code_challenge", "code_oracles", "wasm_judge")
                    )


def test_recompute_training_and_report():
    if not REPORT.exists() or not run.REPORT.exists():
        pytest.skip("paired reports unavailable")
    fit = run.protocol.load(REPORT)
    rows = teaching()
    assert fit["source"] == metadata()
    assert stamped(rows) == fit["text"]
    assert len(rows) == fit["stats"]["rows"] == 13300
    assert sum(v != IGNORE for _, y in rows for v in y) == fit["stats"]["labels"] == 17100
    report = run.protocol.load(run.REPORT)
    assert report["manifest"]["training"] == digest(REPORT)
    assert report["manifest"]["execution"] == digest(ROOT / "program_paired_run.py")
    assert report["manifest"]["weights"] == fit["weights"]
    assert report["attempts"] == 1 and report["complexity_checked"] is False
    assert report["distinct_jobs"] == len(run.protocol.questions())
    for k, group in report["groups"].items():
        assert group["local"] == group["suffix"]
        row = group["local"]
        assert row["items"] == len(run.protocol.AUTHOR if k == "other_author" else run.protocol.PRODUCTS)
        assert row["cases"] == row["items"] * 102
        assert 0 <= row["screened"] <= row["passed"] <= row["static"] <= row["items"]
        assert row["passed"] == row["all_fields"] and not row["correct_fields_but_failed"]
        assert sum(row["status"].values()) == row["items"]


def test_replay_matches_sealed_outputs_and_receipts():
    if not all(p.exists() for p in (MODEL, PARENT, run.SEAL, run.RECEIPT, run.REPORT)):
        pytest.skip("requires local sealed outputs")
    seal = run.protocol.load(run.SEAL)
    receipt = run.protocol.load(run.RECEIPT)
    report = run.protocol.load(run.REPORT)
    assert digest(run.SEAL) == receipt["seal"] == report["seal"]
    assert digest(MODEL) == report["manifest"]["weights"]
    assert digest(PARENT) == run.protocol.load(REPORT)["parent"]
    assert stamped(seal["manifest"]) == receipt["manifest"]
    assert stamped(seal["answers"]) == report["submissions"]
    questions = run.protocol.questions()
    assert seal["answers"] == run.generate(questions)
    assert seal["answers"]["local"] == seal["answers"]["suffix"]
    for i, row in enumerate(seal["answers"]["local"]):
        assert row["question_sha256"] == run.protocol.fingerprint(questions[i])
    assert run.screen(questions)
