"""Properties of the experimental read, write and scoring paths.
Requires only CPU and public reports.
"""

import json
from random import Random
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import one_hot

from natlife.native_confirm_cases import inputs, scenes, withdrawals
from natlife.native_confirm_fit import NEW, matched
from natlife.native_evidence import (
    ACTIONS,
    NAME,
    PARENT,
    Evidence,
    Expression,
    Response,
)
from natlife.native_evidence_cases import inputs as before
from natlife.native_evidence_fit import ABSENCE
from natlife.native_evidence_probe import inventory
from natlife.native_plastic import Match, Plastic
from natlife.native_trace import DIM, FIELDS, STEPS
from natlife.native_trace_fit import REPORT, ROOT, digest, fingerprint
from natlife.twin_probe import strict


def test_active_is_not_synonymous_with_grounded():
    for action in ACTIONS:
        response = Response(torch.empty(0), -1.0, 1.0, "where", 0.0, 0.0, False, action, 1.0)
        assert response.active == (action in ("missing", "partial"))
    stats = inventory(
        [
            dict(text="我记不清", action="missing", active=True, grounded=False),
            dict(text="橱窗", action="other", active=False, grounded=False),
        ]
    )
    assert stats == dict(
        n=2,
        active=1,
        grounded=0,
        answers={"我记不清": 1, "橱窗": 1},
        decisions={"missing": 1, "other": 1},
    )


@pytest.mark.parametrize("action", ACTIONS)
def test_unsupported_does_not_copy_another_record(action, monkeypatch):
    # Deliberately give an unrelated candidate a high lexical activation.
    wrong = torch.ones(STEPS, DIM)
    candidate = Match(wrong, 0.2, 0.98, "where", 0.0, 0.0)
    monkeypatch.setattr(Plastic, "read", lambda self, q: candidate)
    rt = Evidence.__new__(Evidence)
    rt.net = SimpleNamespace(lift=torch.eye(DIM))
    rt.expression = Expression().eval()
    rt.inspect = lambda *args: (
        action,
        1.0,
        torch.tensor([0.0, 1.0, 0.0]),
        one_hot(torch.tensor(1), len(FIELDS)).float(),
    )
    choice = rt.read("something")
    assert not choice.evidence
    if choice.active:
        assert action in ("missing", "partial") and not torch.equal(choice.states, wrong)
    assert choice.field == "where"


def test_non_records_leave_the_write_path_untouched(monkeypatch):
    calls = []

    def record(self, event):
        calls.append(event)
        return dict(role="write", update=0.1, writes=[{}])

    monkeypatch.setattr(Plastic, "write", record)
    rt = Evidence.__new__(Evidence)
    for key in ACTIONS:
        rt.inspect = lambda text: (key, 0.9, torch.tensor([0.8, 0.1, 0.1]), torch.empty(0))
        row = rt.write(key)
        assert bool(row["writes"]) == (key == "record")
    assert calls == ["record"]


def test_expression_is_trained_for_both_kinds_of_absence():
    assert len(ABSENCE) == len(FIELDS)
    expression = Expression()
    keys = torch.eye(len(FIELDS)).repeat_interleave(2, dim=0)
    kinds = torch.eye(2).repeat(len(FIELDS), 1)
    y = expression(keys, kinds)
    assert y.shape == (len(FIELDS) * 2, STEPS, DIM)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.norm(dim=-1), torch.ones(y.shape[:-1]))
    y[:, :, 0].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in expression.parameters())


def test_confirmations_have_both_polarities_and_disjoint_material():
    known = list(scenes())
    held = {fingerprint(x) for x in inputs()}
    assert len(known) == 16 and len(held) == 192
    assert all(row[1] != row[2] for row in known)
    assert not held.intersection(map(fingerprint, before()))
    negative = list(withdrawals())
    assert len(negative) == 96
    for index, row in enumerate(known):
        assert all(row[0] in t and row[2] in t for _, t in negative[index * 6 : index * 6 + 6])
    r = Random(33477)
    for i in range(60):
        rows = list(matched(r))
        assert {role for t, role, k in rows} == {0, 1, 2}
        assert all((role != 0) == (k == 1) for t, role, k in rows)
        assert all(len(t) > 0 and fingerprint(t) not in held for t, role, k in rows)


def read(name):
    p = REPORT / (name + ".json")
    if not p.exists():
        pytest.skip("optional public experiment not installed")
    return json.loads(p.read_text(encoding="utf8"))


@pytest.mark.parametrize("name", [NAME, NEW])
def test_public_results_recompute_from_actual_generated_strings(name):
    fit = read("train_" + name)
    report = read(name + "_evaluation")
    assert fit["parent"] == read("native_trace_fit_" + PARENT)["sha256"]
    assert fit["sha256"] == report["weights"]["evidence"]
    for data in (fit, report):
        for key, h in data["sources"].items():
            assert digest(ROOT / key) == h
    assert report["reset_verified"]
    assert not any(n for v in report["overlaps"].values() for n in v.values())
    for tag in ("empty", "near", "forgotten", "retained"):
        row = report["fresh"][tag]
        assert row["summary"] == inventory(row["replies"])
        assert len(row["replies"]) == 12
    for key in ("negatives", "temporal_controls", "prior_controls", "fresh_controls"):
        trial = report[key]
        assert trial["changed"] == sum(x["changed"] for x in trial["rows"])
    for key, group in report["groups"].items():
        results = [
            [strict(a["text"]) == t for a, t in zip(row["replies"], row["targets"], strict=True)]
            for row in group
        ]
        assert sum(map(sum, results)) == report["scores"][key]["correct"]
        assert sum(map(all, results)) == report["scores"][key]["both"]


def test_scenes_check_prior_knowledge_and_all_controls():
    data = read(NEW + "_extension")
    assert data["count"] == 192 and not any(data["overlaps"].values())
    assert all(digest(ROOT / k) == h for k, h in data["sources"].items())
    assert data["cases"] == [list(x) for x in scenes()]
    for key, row in data["results"].items():
        assert len(row["rows"]) == 16
        if key == "missing":
            continue
        target = 2 if key == "corrected" else 1
        assert row["stats"]["correct"] == sum(
            strict(v["reply"]["text"]) == event[target]
            for v, event in zip(row["rows"], data["cases"], strict=True)
        )
    ctrl = data["controls"]
    assert ctrl["n"] == len(ctrl["rows"]) == 96
    assert ctrl["changes"] == sum(r["changed"] for r in ctrl["rows"])
    assert ctrl["correct"] == sum(
        strict(r["reply"]["text"]) == data["cases"][i // 6][1] for i, r in enumerate(ctrl["rows"])
    )
