import hashlib
import json
from pathlib import Path

import pytest

from natlife.code_challenge import TASKS, parse, prompt
from natlife.code_oracles import examples
from natlife.code_retention import TASKS as RETENTION
from natlife.wasm_judge import ASSETS, check, same

ROOT = Path(__file__).resolve().parents[1]


def report(name):
    return json.loads((ROOT / "natlife" / "results" / (name + ".json")).read_text(encoding="utf8"))


def test_types_and_incomplete_submissions():
    assert not same(True, 1) and not same(0, False) and not same([1], [True])
    assert same(["foo"], ["foo"]) and same([0, 1], [0, 1]) and same("", "")
    assert check(None, "def solve(:", [])["status"] == "syntax"
    assert check(None, "def bad(): pass", [])["status"] == "missing"


@pytest.mark.skipif(not (ASSETS / "pyodide.js").exists(), reason="local Pyodide not installed")
def test_offline_python_and_deadline():
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            inputs = [([1], 2), ([3], 4)]
            assert check(browser, "def solve(x): return x+1", inputs)["passed"] == 2
            assert check(browser, "def solve(x): return 2", inputs)["passed"] == 1
            assert check(browser, "def solve(x): return 1//0", inputs)["status"] == "runtime"
            assert check(browser, "def solve(x):\n    while True: pass", inputs)["status"] == "timeout"
            assert check(browser, "def solve(x): return x+1", inputs)["passed"] == 2
        finally:
            browser.close()


def test_training_chain_and_development_prompts():
    for parent, name in [("python40", "python48"), ("python48", "python56")]:
        r = report("train_" + name)
        assert r["parent_sha256"] == report("train_" + parent)["sha256"]
        data = (ROOT / r["data"].replace(chr(92), "/")).read_bytes()
        assert hashlib.sha256(data).hexdigest() == r["data_sha256"]
        rows = [json.loads(x) for x in data.decode().splitlines()]
        assert len(rows) == r["rows"]
        for row in rows:
            assert parse(row["target"]) == "requires_judge"
            q = row["messages"][-1]["content"]
            assert not any(t in q for t in TASKS)
            assert q not in [t for t, _ in RETENTION]


def test_score_provenance():
    for tag in ("python40", "python48", "python56"):
        code = report("code_" + tag)
        checked = report("judged_code_" + tag)
        separate = report("retention_" + tag)
        assert (
            checked["sha256"] == code["sha256"] == report("train_" + tag)["sha256"] == separate["sha256"]
        )
        assert code["audit"]["slow_state_unchanged"] and code["audit"]["live_memory_unchanged"]
        assert [c["question"] for c in code["cases"]] == [prompt(q) for q in TASKS]
        for i, (source, result) in enumerate(zip(code["cases"], checked["cases"], strict=True)):
            assert hashlib.sha256(source["answer"].encode()).hexdigest() == result["submission"]
            assert result["total"] == len(list(examples(i, seed=checked["seed"])))
            assert (result["passed"] == result["total"]) == (result["status"] == "small_cases_passed")
            if "counterexample" in result:
                x = result["counterexample"]
                assert not same(x["expected"], x["observed"].get("value"))
        assert [c["question"] for c in separate["cases"]] == [q for q, _ in RETENTION]
        for group in ("prior", "additional"):
            assert separate["passed"][group] == sum(
                r["passed"] == r["total"] and r["group"] == group for r in separate["cases"]
            )
        assert checked["small_cases_passed"] == sum(
            r["status"] == "small_cases_passed" for r in checked["cases"]
        )
