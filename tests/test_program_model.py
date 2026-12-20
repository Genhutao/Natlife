"""Separate previously seen programs, unseen tasks, syntax, execution, and hardware parity."""

import hashlib
import json

import pytest
import torch

from natlife.code_challenge import TASKS, parse, prompt
from natlife.concept_train import ROOT
from natlife.program_model import lex, load_program
from natlife.program_train import split
from natlife.unseen_challenge import TASKS as HELD_OUT


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


def test_training_isolated_and_round_trips():
    train, validation = split()
    assert len(train) == 440 and len(validation) == 106
    assert len({q for q, p in train + validation}) == len(train) + len(validation)
    assert {p for q, p in train} == {p for q, p in validation}
    reserved = {prompt(x) for x in (*TASKS, *HELD_OUT)}
    assert not reserved.intersection({q for q, p in train + validation})
    for q, p in train + validation:
        assert "".join(lex(p)) == p
        assert parse(p) == "requires_judge"
    for suffix in ("program", "grounded"):
        data = read("train_n1_" + suffix)
        assert (
            data["sha256_train"]
            == hashlib.sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest()
        )


@pytest.mark.parametrize("name", ["n1_program", "n1_grounded"])
def test_real_submissions_linked_to_weights(name):
    run = read("program_" + name)
    gpu = read("gpu_" + name)
    assert run["sha256"] == gpu["sha256"] == read("train_" + name)["sha256"]
    assert run["attempts"] == 1 and run["complexity_checked"] is False
    for group, tasks in [("original", TASKS), ("held_out", HELD_OUT)]:
        subset = run[group]
        assert len(subset["cases"]) == len(tasks) == 10
        passed = 0
        for task, row in zip(tasks, subset["cases"], strict=True):
            assert hashlib.sha256(prompt(task).encode()).hexdigest() == row["question_sha256"]
            assert hashlib.sha256(row["answer"].encode()).hexdigest() == row["submission"]
            assert row["total"] >= 64 and 0 <= row["passed"] <= row["total"]
            if row["status"] == "small_cases_passed":
                assert row["passed"] == row["total"]
                passed += 1
            else:
                assert row["passed"] < row["total"]
        assert passed / len(tasks) == subset["pass_upper_bound"]
    assert gpu["passed"] and all(c["cpu_ids"] == c["gpu_ids"] for c in gpu["cases"])


@pytest.mark.parametrize("name", ["n1_program", "n1_grounded"])
def test_replay_without_teacher_or_training_corpus(name):
    path = ROOT / "adapters" / (name + ".pt")
    if not path.is_file():
        pytest.skip("no trained checkpoint")
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        model = load_program(path)
        questions = [prompt(t) for t in (*TASKS, *HELD_OUT)]
        report = read("program_" + name)
        expected = [
            (c["answer"], c["eos"]) for g in ("original", "held_out") for c in report[g]["cases"]
        ]
        assert model.generate(questions) == expected
    finally:
        torch.set_num_threads(prev)
