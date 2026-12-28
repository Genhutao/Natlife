"""Greedy held-out code generation evaluated only in the offline WASM judge."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

from .continual import digest
from .distill import messages_to_prompt_ids
from .joint_scenes import write_once
from .program_teacher import (
    DEFAULT_DB,
    _merge,
    audit_task,
    parse_audit,
    parse_problem,
)
from . import wasm_judge

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "natlife" / "results"
STORE = ROOT / "natlife" / "adapters" / "studio"


def extract_code(text: str) -> tuple[str, str]:
    if not isinstance(text, str) or not text.strip():
        return "", "missing"
    match = re.search(r"`{3}(?:python|py)?\s*\n(.*?)`{3}", text, re.S | re.I)
    code = match[1].strip() if match else text.strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return code, "syntax"
    if not any(isinstance(node, ast.FunctionDef) and node.name == "solve" for node in tree.body):
        return code, "missing"
    return code, "requires_judge"


def problem_data(db: sqlite3.Connection, meta: dict) -> dict:
    row = db.execute(
        "select payload from accepted where uid=? and version='program2_problem'",
        (meta["problem_uid"],),
    ).fetchone()
    if not row:
        raise ValueError("missing problem")
    return parse_problem(row[0])


def audit_sets(db: sqlite3.Connection, meta: dict) -> list[list[dict]]:
    data = problem_data(db, meta)
    sets = []
    for variant in (0, 1):
        task = audit_task(meta["serial"], meta["family"], meta["seed"],
                          data["question"], data["signature"], variant)
        hit = db.execute("select payload from accepted where uid=?", (task.uid,)).fetchone()
        if not hit:
            raise ValueError("missing independent tests")
        sets.append(parse_audit(hit[0])["tests"])
    return sets


def load_dev(tag: str) -> list[dict]:
    path = STORE / f"code_training_{tag}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    return [row for row in rows if row["meta"].get("part") == "dev"]


def report_path(data_tag: str, tag: str | None = None) -> Path:
    """Keep the held-out dataset name separate from a specific evaluated build."""
    return RESULTS / f"code_eval_{tag or data_tag}.json"


def evaluate(weights: Path, data_tag: str, *, tag: str | None = None,
             threads: int = 4, limit: int = 768,
             db_path: Path = DEFAULT_DB) -> dict:
    rows = load_dev(data_tag)
    if not rows:
        raise ValueError("no development rows")
    from fusion.frozen import FrozenAdhara
    from .adhara_lora import load_lora

    fw = FrozenAdhara(threads=threads).load()
    loaded = load_lora(fw.model, weights)
    if loaded["unexpected"]:
        raise ValueError("adapter contains unexpected tensors")
    lora = {"r": loaded["r"], "alpha": loaded["alpha"], "loaded": loaded["loaded"],
            "unexpected": len(loaded["unexpected"])}
    fw.model.eval()
    con = sqlite3.connect(db_path, timeout=90)
    cases = []
    started = time.monotonic()
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                control = wasm_judge.execute(browser, "def solve(x):\n    return x*x", [[7]])
                if control != {"data": [{"value": 49}]}:
                    raise RuntimeError("execution control failed")
                for row in rows:
                    meta = row["meta"]
                    tests = _merge(*audit_sets(con, meta))
                    ids = messages_to_prompt_ids(fw.tokenizer, row["messages"])
                    budget = min(limit, fw.eff_ctx - len(ids))
                    if budget < 64:
                        cases.append({"serial": meta["serial"], "parsed": "prompt_length",
                                      "prompt_tokens": len(ids), "total": len(tests), "passed": 0,
                                      "status": "prompt_length"})
                        continue
                    generated = fw.generate(ids, max_new_tokens=budget, temperature=0.0)
                    code, parsed = extract_code(generated.text)
                    record = {
                        "serial": meta["serial"], "parsed": parsed,
                        "prompt_tokens": generated.prompt_tokens,
                        "generated_tokens": generated.generated_tokens,
                        "elapsed_sec": generated.elapsed_sec,
                        "submission_sha256": hashlib.sha256(code.encode()).hexdigest(),
                        "total": len(tests), "passed": 0,
                    }
                    if parsed == "requires_judge":
                        result = wasm_judge.execute(browser, code, [test["args"] for test in tests], ms=4000)
                        if result.get("error") or not isinstance(result.get("data"), list) or len(result["data"]) != len(tests):
                            record["status"] = "runtime:" + str(result.get("error", "shape"))[:80]
                        else:
                            good = sum(
                                1 for test, actual in zip(tests, result["data"], strict=True)
                                if "value" in actual and wasm_judge.same(test["expected"], actual["value"])
                            )
                            record["passed"] = good
                            record["status"] = "passed" if good == len(tests) else "wrong"
                    else:
                        record["status"] = parsed
                    cases.append(record)
            finally:
                browser.close()
    finally:
        con.close()
    report = {
        "protocol": "single greedy held-out generation per unseen synthetic problem; two independent test sets; offline Pyodide only",
        "tag": tag or data_tag, "data_tag": data_tag,
        "weights": weights.name, "weights_sha256": digest(weights), "lora": lora,
        "threads": threads, "max_new_tokens": limit, "dev_cases": len(cases),
        "passed": sum(case["status"] == "passed" for case in cases),
        "parsed": sum(case["parsed"] == "requires_judge" for case in cases),
        "elapsed": round(time.monotonic() - started, 2), "cases": cases,
        "complexity_checked": False,
    }
    out = report_path(data_tag, tag)
    if out.exists():
        raise FileExistsError(out)
    write_once(out, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--data-tag", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=768)
    args = parser.parse_args()
    if args.threads < 1 or not 64 <= args.limit <= 1500:
        parser.error("invalid evaluation limit")
    report = evaluate(args.weights, args.data_tag, tag=args.tag,
                      threads=args.threads, limit=args.limit)
    print(json.dumps({k: report[k] for k in ("tag", "dev_cases", "passed", "parsed", "elapsed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
