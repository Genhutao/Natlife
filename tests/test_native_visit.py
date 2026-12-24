"""Inspect paired, unconstrained outputs with the original expectations."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from natlife.native_revisit_probe import probes, stats

ROOT = Path(__file__).resolve().parents[1] / "natlife"


def report(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


@pytest.mark.parametrize("name", ["native_visit_v7", "native_visit_v10", "native_revisit_v10"])
def test_recall_receipts(name):
    data = report(name)
    assert data["reset_verified"]
    for path, digest in data["sources"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def test_retry_cannot_change_question_labels_or_existing_evidence():
    data = report("native_revisit_v10")["tests"]
    for group, events, queries in probes():
        assert data[group]["events"] == events
        groups = data[group]["results"]
        for side in ("one", "retry"):
            part = groups[side]
            assert stats(part["rows"]) == part["scores"]
            assert [(r["question"], r["expected"]) for r in part["rows"]] == queries
        for a, b in zip(groups["one"]["rows"], groups["retry"]["rows"], strict=True):
            if a["reply"]["grounded"]:
                assert not b["recovered"]
                assert a["reply"]["text"] == b["reply"]["text"]
                assert b["reply"]["grounded"]


def test_recompute_free_generation_metrics():
    from natlife.native_metric_probe import score

    for tag in ("legacy", "pairs", "pointer", "transfer"):
        result = report("native_metric_" + tag)
        assert result["reset_verified"]
        assert not any(result["overlap"].values())
        for path, d in result["sources"].items():
            assert sha256((ROOT / path).read_bytes()).hexdigest() == d, path
        groups = list(result["tests"].values())
        if tag == "transfer":
            groups = [r for branch in groups for r in branch.values()]
        groups.extend(result.get("legacy", {}).values())
        groups.extend(result.get("scalar_legacy", {}).values())
        for part in groups:
            assert part["stats"] == score(part["rows"])


def test_retrieval_does_not_recover_destroyed_writes():
    a = report("native_metric_pointer")["tests"]
    assert a["cosine"]["writes"]["occupied"] == a["read_only"]["writes"]["occupied"] == 29
    assert a["both"]["writes"]["occupied"] == 32
    assert a["read_only"]["stats"]["supported"] == 29
    assert a["both"]["stats"]["supported"] == 32
    b = report("native_metric_transfer")
    for branch in b["tests"].values():
        assert branch["spaced"]["stats"]["supported"] == 48
        assert branch["lost"]["stats"]["absent"] == 48
        assert branch["lost"]["stats"]["false"] == 0
        for item, expired in zip(branch["spaced"]["rows"], branch["lost"]["rows"], strict=True):
            assert item["question"] == expired["question"]
            assert item["grounded"] and not expired["grounded"]
