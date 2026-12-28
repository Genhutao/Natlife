"""Public-code evaluator rewrites only tests and runs them outside model input."""
import gzip
import json
from natlife import public_code_eval


def test_humaneval_suite_calls_check_against_solve():
    row = {"meta": {"source": "human_eval", "task_id": "HumanEval/7"}}
    human = {7: {"test": "def check(candidate):\n    assert candidate(2) == 4"}} 
    suite = public_code_eval.suite_for(row, human, {})
    assert suite["entry_point"] == "solve"
    assert "check(solve)" in suite["tests"][0]
    assert "expected" not in suite["tests"][0]


def test_mbpp_suite_rewrites_original_name_but_keeps_assertions(tmp_path):
    row = {"meta": {"source": "mbpp_sanitized", "task_id": 999, "entry_point": "add_numbers"}}
    raw = [{"task_id": 999, "test_list": ["assert add_numbers(2, 3) == 5"],
            "test_imports": ["import math"]}]
    (tmp_path / "mbpp.json").write_text(json.dumps(raw), encoding="utf8")
    mbpp = {999: raw[0]}
    suite = public_code_eval.suite_for(row, {}, mbpp)
    assert suite["tests"] == ["assert solve(2, 3) == 5"]
    assert suite["imports"] == ["import math"]


def test_public_evaluation_control_runner_executes_assertions():
    # The runner string is used only inside the offline Pyodide worker in production.
    assert "_evaluate(_source,json.loads(_args_json))" in public_code_eval.RUNNER
    assert "exec(compile(test,'<test>','exec'),env)" in public_code_eval.RUNNER


def test_partial_sample_is_stratified_across_sources(monkeypatch):
    def row(tag, i):
        return {"messages": [{"role": "user", "content": f"{tag}-{i}"}],
                "meta": {"source": tag, "task_id": f"{tag}-{i}"}}
    data = {"humaneval": [row("humaneval", i) for i in range(3)],
            "mbpp": [row("mbpp", i) for i in range(3)]}
    monkeypatch.setattr(public_code_eval, "load_dev", lambda tag: data[tag])
    rows = public_code_eval.load_rows(("humaneval", "mbpp"), 4)
    assert [r["meta"]["source"] for r in rows] == ["humaneval", "mbpp", "humaneval", "mbpp"]
