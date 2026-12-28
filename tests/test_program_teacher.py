"""Contracts for separated and execution-verified code distillation."""

import json
import sqlite3

import pytest

from natlife import program_teacher, wasm_judge
from natlife.program_teacher import (
    FAMILIES,
    audit_task,
    audits,
    form_task,
    parse_audit,
    parse_problem,
    parse_solution,
    safe_program,
    solution_task,
    solution_tasks,
    verify_ledger,
)


def problem():
    signature = "def solve(nums: list[int]) -> int:"
    question = (
        "请实现一个函数，给定只包含整数的列表 nums，返回所有元素的整数和。"
        "输入可以为空，元素可正可负，不得修改原列表。请使用给定签名 "
        + signature
        + " 作答，只返回整数结果，不要读写文件，也不能依赖随机状态。"
    )
    return {"question": question, "signature": signature}


def solution():
    return "def solve(nums):\n    total = 0\n    for value in nums:\n        total += value\n    return total"


def solution_alt():
    return "def solve(nums):\n    answer = sum(nums)\n    return answer"


def independent(offset):
    return {
        "tests": [
            {"args": [[offset + i]], "expected": offset + i}
            for i in range(12)
        ]
    }


def test_problem_task_is_deterministic_and_separated_from_code_and_tests():
    first = form_task(17, 27138)
    second = form_task(17, 27138)
    assert first == second and first.uid == second.uid
    assert first.version == "program2_problem"
    assert first.family == FAMILIES[17 % len(FAMILIES)]
    prompt = first.messages[1]["content"]
    assert "question、signature" in prompt and "solution" not in prompt


def test_parsers_strictly_validate_signature_and_safe_solution():
    data = problem()
    parsed = parse_problem(json.dumps(data, ensure_ascii=False))
    assert parsed == data
    fenced = "```json\n" + json.dumps(data, ensure_ascii=False) + "\n```"
    assert parse_problem(fenced) == data
    no_colon = dict(data, signature=data["signature"].rstrip(":"))
    assert parse_problem(json.dumps(no_colon, ensure_ascii=False))["signature"].endswith("int")

    assert parse_solution(json.dumps({"solution": solution()}))["solution"] == solution()
    for code in (
        "import os\ndef solve(nums):\n    return len(nums)\n    # padding to satisfy minimum code length",
        "def solve(nums):\n    return open('secret').read()\n    # padding to satisfy minimum code length",
        "print('side effect')\ndef solve(nums):\n    return len(nums)\n    # padding to satisfy minimum code length",
        "def solve(nums):\n    return nums.__class__\n    # padding to satisfy minimum code length",
    ):
        with pytest.raises(ValueError):
            safe_program(code)


def test_two_solution_and_audit_tasks_hide_each_others_outputs(tmp_path):
    data = problem()
    db = tmp_path / "usage.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "create table accepted(uid text primary key, serial integer, family text, level text, "
        "payload text not null, version text, seed integer, model text)"
    )
    con.execute(
        "insert into accepted values(?,?,?,?,?,?,?,?)",
        (form_task(7).uid, 7, FAMILIES[7 % len(FAMILIES)], "problem_only",
         json.dumps(data, ensure_ascii=False), "program2_problem", 27138, "teacher"),
    )
    con.commit()
    solutions = solution_tasks(con, 7, 1, 27138)
    tests = audits(con, 7, 1, 27138)
    con.close()
    assert len(solutions) == len(tests) == 2
    assert solutions[0].version.endswith("0") and solutions[1].version.endswith("1")
    assert tests[0].version.endswith("0") and tests[1].version.endswith("1")
    assert solutions[0].uid != solutions[1].uid and tests[0].uid != tests[1].uid
    for task in solutions:
        assert data["question"] in task.messages[1]["content"]
        assert "tests" not in task.messages[1]["content"]
    for task in tests:
        assert data["question"] in task.messages[1]["content"]
        assert solution() not in task.messages[1]["content"]


def test_audit_parser_requires_twelve_unique_cases():
    parsed = parse_audit(json.dumps(independent(0), ensure_ascii=False))
    assert len(parsed["tests"]) == 12
    fewer = {"tests": independent(0)["tests"][:-1]}
    with pytest.raises(ValueError, match="test_count"):
        parse_audit(json.dumps(fewer, ensure_ascii=False))


def test_verify_requires_candidate_to_pass_both_independent_sets(tmp_path, monkeypatch):
    data = problem()
    family = FAMILIES[7 % len(FAMILIES)]
    seed = 27138
    tasks = [form_task(7)]
    solution_tasks_ = [solution_task(7, family, seed, data["question"], data["signature"], v) for v in (0, 1)]
    audit_tasks = [audit_task(7, family, seed, data["question"], data["signature"], v) for v in (0, 1)]
    payloads = [independent(0), independent(20)]
    payloads[0]["tests"][-1]["expected"] += 1000
    payloads[1]["tests"][-1]["expected"] += 1000
    db = tmp_path / "usage.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "create table accepted(uid text primary key, serial integer, family text, level text, "
        "payload text not null, version text, seed integer, model text)"
    )
    rows = [
        (tasks[0].uid, 7, family, "problem_only", json.dumps(data, ensure_ascii=False), "program2_problem", seed, "teacher"),
        (solution_tasks_[0].uid, 7, family, "solution", json.dumps({"solution": solution()}), "program2_solution0", seed, "teacher"),
        (solution_tasks_[1].uid, 7, family, "solution", json.dumps({"solution": solution_alt()}), "program2_solution1", seed, "teacher"),
        (audit_tasks[0].uid, 7, family, "tests", json.dumps(payloads[0]), "program2_audit0", seed, "teacher"),
        (audit_tasks[1].uid, 7, family, "tests", json.dumps(payloads[1]), "program2_audit1", seed, "teacher"),
    ]
    con.executemany("insert into accepted values(?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    calls = []

    def execute(browser, source, inputs, ms=3000):
        calls.append((source, inputs, ms))
        return {"data": [{"value": args[0][0]} for args in inputs]}

    monkeypatch.setattr(wasm_judge, "execute", execute)
    out = tmp_path / "verified.json"
    report = verify_ledger(db, out, start=7, count=1, seed=seed, browser=object())
    assert report["problems_accepted"] == 1 and report["verified"] == 1
    assert report["covered_cases"] == report["homogeneous_cases"] == 24
    assert report["confirmation_cases"] == 24 and report["confirmed_cases"] == 22
    assert report["candidate_executions"] == 2 and len(calls) == 2
    assert {call[0] for call in calls} == {solution(), solution_alt()}
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["rows"][0]["covered_cases"] == 24


def test_verify_rejects_two_distinct_solutions_that_disagree(tmp_path, monkeypatch):
    data = problem()
    family, seed = FAMILIES[7 % len(FAMILIES)], 27138
    p_task = form_task(7)
    s0 = solution_task(7, family, seed, data["question"], data["signature"], 0)
    s1 = solution_task(7, family, seed, data["question"], data["signature"], 1)
    a0 = audit_task(7, family, seed, data["question"], data["signature"], 0)
    a1 = audit_task(7, family, seed, data["question"], data["signature"], 1)
    wrong = "def solve(nums):\n    count = 0\n    for _ in nums:\n        count += 1\n    return count"
    sets = [independent(0), independent(20)]
    db = tmp_path / "usage.sqlite3"
    con = sqlite3.connect(db)
    con.execute(
        "create table accepted(uid text primary key, serial integer, family text, level text, "
        "payload text not null, version text, seed integer, model text)"
    )
    con.executemany(
        "insert into accepted values(?,?,?,?,?,?,?,?)",
        (
            (p_task.uid, 7, family, "problem", json.dumps(data, ensure_ascii=False), "program2_problem", seed, "teacher"),
            (s0.uid, 7, family, "solution", json.dumps({"solution": solution()}), "program2_solution0", seed, "teacher"),
            (s1.uid, 7, family, "solution", json.dumps({"solution": wrong}), "program2_solution1", seed, "teacher"),
            (a0.uid, 7, family, "tests", json.dumps(sets[0]), "program2_audit0", seed, "teacher"),
            (a1.uid, 7, family, "tests", json.dumps(sets[1]), "program2_audit1", seed, "teacher"),
        ),
    )
    con.commit(); con.close()
    monkeypatch.setattr(wasm_judge, "execute", lambda browser, source, inputs, ms=3000: {
        "data": [{"value": args[0][0]} for args in inputs]
        if source == solution() else [{"value": 1} for _ in inputs]
    })
    report = verify_ledger(db, tmp_path / "out.json", start=7, count=1, seed=seed, browser=object())
    assert report["verified"] == 0 and report["failures"][0]["reason"] == "implementation_disagreement"
