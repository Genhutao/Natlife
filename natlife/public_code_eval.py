"""Independent offline Pyodide evaluation for HumanEval/MBPP development rows."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

from .code_eval import RESULTS, extract_code, load_dev
from .joint_scenes import write_once
from . import wasm_judge

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HUMANEVAL = ROOT / ".tools" / "human_eval" / "HumanEval.jsonl.gz"
DEFAULT_MBPP = ROOT / ".tools" / "mbpp" / "sanitized-mbpp.json"
RUNNER = """
import json
def _evaluate(src,spec):
    ns={}
    try:
        exec(compile(src,'<model>','exec'),ns)
        if 'solve' not in ns or not callable(ns['solve']):
            return json.dumps([{'ok':False,'error':'missing solve'}])
    except BaseException as e:
        return json.dumps([{'ok':False,'error':type(e).__name__}])
    out=[]
    for test in spec.get('tests',[]):
        env=dict(ns)
        try:
            for imp in spec.get('imports',[]):
                exec(compile(imp,'<import>','exec'),env)
            exec(compile(test,'<test>','exec'),env)
            out.append({'ok':True})
        except AssertionError:
            out.append({'ok':False,'error':'assertion'})
        except BaseException as e:
            out.append({'ok':False,'error':type(e).__name__})
    return json.dumps(out,allow_nan=False)
_evaluate(_source,json.loads(_args_json))
"""


def _humaneval(raw_path: Path) -> dict[int, dict]:
    payload = gzip.open(raw_path, "rt", encoding="utf8").read().splitlines()
    return {int(json.loads(line)["task_id"].split("/")[-1]): json.loads(line)
            for line in payload if line.strip()}


def _mbpp(raw_path: Path) -> dict[int, dict]:
    return {int(row["task_id"]): row for row in json.loads(raw_path.read_text(encoding="utf8"))}


def suite_for(row: dict, human: dict[int, dict], mbpp: dict[int, dict]) -> dict:
    meta = row["meta"]
    source = meta["source"]
    raw_id = meta["task_id"]
    task_id = int(str(raw_id).split("/")[-1]) if source == "human_eval" else int(raw_id)
    if source == "human_eval":
        original = human[task_id]
        return {"tests": [str(original["test"]).rstrip() + "\ncheck(solve)"],
                "imports": [], "entry_point": "solve"}
    if source == "mbpp_sanitized":
        original = mbpp[task_id]
        entry = str(meta["entry_point"])
        tests = [re.sub(rf"\b{re.escape(entry)}\b", "solve", str(test)) for test in original["test_list"]]
        return {"tests": tests, "imports": [str(x) for x in original.get("test_imports", [])],
                "entry_point": "solve"}
    raise ValueError(source)


def load_rows(tags=("humaneval", "mbpp"), limit=0):
    buckets, seen = [], set()
    for tag in tags:
        bucket = []
        for row in load_dev(tag):
            key = row["messages"][0]["content"]
            if key in seen:
                continue
            seen.add(key)
            bucket.append(row)
        if bucket:
            buckets.append(bucket)
    if limit:
        rows = []
        index = 0
        while len(rows) < limit and any(index < len(b) for b in buckets):
            for bucket in buckets:
                if index < len(bucket) and len(rows) < limit:
                    rows.append(bucket[index])
            index += 1
        return rows
    return [row for bucket in buckets for row in bucket]


def _execute(browser, src, spec, ms=5000):
    if len(src) > 32768 or not isinstance(spec, dict):
        raise ValueError("unexpected public-code submission")
    context = browser.new_context(service_workers="block", offline=True, accept_downloads=False)
    try:
        context.route("**/*", wasm_judge.intercept)
        page = context.new_page()
        page.goto(wasm_judge.ORIGIN)
        return page.evaluate(wasm_judge.LAUNCH,
                             dict(src=src, inputs=spec, runner=RUNNER, ms=ms))
    finally:
        context.close()


def run_checks(browser, code, spec, ms=5000):
    result = _execute(browser, code, spec, ms=ms)
    if result.get("error"):
        return {"status": "worker:" + str(result["error"])[:80], "passed": 0, "total": len(spec["tests"])}
    answers = result.get("data")
    if not isinstance(answers, list) or len(answers) != len(spec["tests"]):
        return {"status": "worker_shape", "passed": 0, "total": len(spec["tests"])}
    passed = sum(bool(x.get("ok")) for x in answers if isinstance(x, dict))
    if passed == len(spec["tests"]):
        status = "passed"
    else:
        first = next((x for x in answers if isinstance(x, dict) and not x.get("ok")), {})
        status = "runtime:" + str(first.get("error", "shape"))[:80]
    return {"status": status, "passed": passed, "total": len(spec["tests"]),
            "observations": answers}


def evaluate(weights: Path, tags=("humaneval", "mbpp"), *, report_tag: str,
             threads: int = 4, limit: int = 768, max_tasks: int = 0,
             humaneval_source: Path = DEFAULT_HUMANEVAL, mbpp_source: Path = DEFAULT_MBPP) -> dict:
    from fusion.frozen import FrozenAdhara
    from .adhara_lora import load_lora

    rows = load_rows(tags, max_tasks)
    if not rows:
        raise ValueError("no development rows")
    human, mbpp = _humaneval(humaneval_source), _mbpp(mbpp_source)
    fw = FrozenAdhara(threads=threads).load()
    loaded = load_lora(fw.model, weights)
    if loaded["unexpected"]:
        raise ValueError("unexpected adapter tensors")
    fw.model.eval()
    cases = []
    started = time.monotonic()
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            control = run_checks(browser, "def solve(x):\n    return x*x",
                                 {"tests": ["assert solve(7) == 49"], "imports": []})
            if control["status"] != "passed":
                raise RuntimeError("Pyodide public-code control failed")
            for row in rows:
                meta = row["meta"]
                ids = __import__("natlife.distill", fromlist=["messages_to_prompt_ids"]).messages_to_prompt_ids(
                    fw.tokenizer, row["messages"]
                )
                budget = min(limit, fw.eff_ctx - len(ids))
                if budget < 64:
                    cases.append({"task_id": meta["task_id"], "source": meta["source"],
                                  "status": "prompt_length", "passed": 0, "total": 0})
                    continue
                generated = fw.generate(ids, max_new_tokens=budget, temperature=0.0)
                code, parsed = extract_code(generated.text)
                record = {"task_id": meta["task_id"], "source": meta["source"], "parsed": parsed,
                          "prompt_tokens": generated.prompt_tokens, "generated_tokens": generated.generated_tokens,
                          "elapsed_sec": generated.elapsed_sec, "submission_sha256": hashlib.sha256(code.encode()).hexdigest()}
                if parsed == "requires_judge":
                    spec = suite_for(row, human, mbpp)
                    record.update(run_checks(browser, code, spec))
                else:
                    record.update(status=parsed, passed=0, total=0)
                cases.append(record)
                print(meta["source"], meta["task_id"], record["status"], record["passed"], record.get("total"), flush=True)
        finally:
            browser.close()
    report = {"protocol": "greedy independent Pyodide execution on public development rows; original tests outside model input",
              "tag": report_tag, "data_tags": list(tags), "weights": weights.name,
              "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(), "threads": threads,
              "max_new_tokens": limit, "cases": cases,
              "cases_total": len(cases), "passed": sum(c["status"] == "passed" for c in cases),
              "elapsed": round(time.monotonic() - started, 2)}
    out = RESULTS / f"public_code_eval_{report_tag}.json"
    if out.exists():
        raise FileExistsError(out)
    write_once(out, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--report-tag", required=True)
    p.add_argument("--data-tags", nargs="+", default=["humaneval", "mbpp"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--max-tasks", type=int, default=0)
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_]{1,60}", a.report_tag) or a.max_tasks < 0:
        p.error("invalid arguments")
    r = evaluate(a.weights, a.data_tags, report_tag=a.report_tag, threads=a.threads,
                 limit=a.limit, max_tasks=a.max_tasks)
    print(json.dumps({k: r[k] for k in ("tag", "cases_total", "passed", "elapsed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
