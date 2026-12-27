"""Audit and memory guards exercised with synthetic metadata and no model or judge."""

from pathlib import Path

import pytest

from natlife import program_align_guard as budget
from natlife import program_align_run as runner


def test_suites_are_development_only():
    assert runner.SUITES == ("composition", "development")
    with pytest.raises(ValueError, match="development"):
        runner.artifacts("x", "challenge")
    with pytest.raises(ValueError, match="development"):
        runner.execute("x", "challenge", "seal")
    with pytest.raises(ValueError, match="invalid stage"):
        runner.execute("x", "composition", "retry")
    assert all(isinstance(p, Path) for p in runner.artifacts("x", "development"))


def test_paired_gains_losses_are_not_combined():
    def row(code, passed):
        return {
            "answer": code,
            "status": "small_cases_passed" if passed == 3 else "wrong",
            "passed": passed,
        }

    scores = runner.compare(
        {
            "parent": [row("a", 2), row("b", 3), row("c", 3), row("", 0)],
            "aligned": [row("d", 3), row("e", 1), row("c", 3), row("", 0)],
        },
        ["A", "A", "B", "B"],
    )
    assert scores["all"]["net"] == 0 and scores["all"]["both"] == 1
    assert scores["all"]["changed"] == 2 and scores["all"]["passed_case_delta"] == -1
    assert scores["A"]["gained"] == scores["A"]["lost"] == 1
    assert scores["B"]["gained"] == scores["B"]["lost"] == 0


def test_commit_guard(monkeypatch):
    monkeypatch.setattr(budget, "available_mib", lambda: 8192)
    with pytest.raises(MemoryError, match="reserve"):
        budget.guard()
    monkeypatch.setattr(budget, "available_mib", lambda: 8192 + 768)
    assert budget.guard(768) == 8960
    with pytest.raises(MemoryError):
        budget.guard(769)


def test_memory_pause_does_not_begin_a_batch_below_floor(monkeypatch):
    from natlife import program_align_lowmem as budget

    values = iter([8191, 8192, 5119, 5120])
    pauses = []
    monkeypatch.setattr(budget, "available_mib", lambda: next(values))
    monkeypatch.setattr(budget, "sleep", pauses.append)
    assert budget.checkpoint(starting=True) == 8192
    assert budget.checkpoint() == 5120
    assert pauses == [5, 5]


def test_probe_disjointness_and_abstention():
    import torch

    from natlife.program_align_probe import absolute, counts, selection

    shadow = {str(i): i for i in range(20)}
    train, probe = selection(shadow, 73, 6, 8)
    assert len(train) == 6 and len(probe) == 8
    assert not set(train).intersection(probe)
    assert (train, probe) == selection(dict(reversed(list(shadow.items()))), 73, 6, 8)
    with pytest.raises(ValueError, match="unused"):
        selection(shadow, 73, 18, 3)
    scores = torch.tensor([[[0.0, 1.0, 0.0], [0.0, 1.0, -torch.inf], [0.0, 1.0, 1.0]]])
    at = absolute(scores)
    assert at.tolist() == [[1, 0, 0]]
    gold = torch.tensor([[2, 0, -1]])
    draft = torch.tensor([[[3, 1], [4, 1]]])
    answer = torch.tensor([[4, 3, 0]])
    stats = counts(at, gold, answer, draft, gold)
    assert stats["valid"] == 2 and stats["exact"] == 1
    assert stats["shifted"] == 1 and stats["shifted_correct"] == 0
    assert stats["wrong_action"] == 1 and stats["different_across_forms"] == 1


def test_answer_free_change_categories_and_integrity():
    from hashlib import sha256

    from natlife.program_align_signals import signals

    def prediction(key, text, changed):
        diag = {
            "draft_ended": True,
            "ended": True,
            "steps": len(text),
            "changed": changed,
        }
        return {"question_sha256": key, "answer": text, "diag": diag}

    answers = {
        "parent": [prediction("x", "aa", True), prediction("y", "b", False)],
        "aligned": [prediction("x", "a", False), prediction("y", "bb", True)],
    }
    statuses = {}
    for preds in answers.values():
        for row in preds:
            key = row["question_sha256"], sha256(row["answer"].encode()).hexdigest()
            statuses[key] = "small_cases_passed" if len(row["answer"]) == 1 else "wrong"
    stats = signals(answers, statuses)
    assert stats["restored_draft"]["gained"] == 1
    assert stats["new_edit"]["lost"] == 1
    assert stats["all"]["changed"] == 2
    answers["aligned"][0]["diag"]["draft_ended"] = False
    with pytest.raises(ValueError, match="termination"):
        signals(answers)
