"""Offline evaluation of local model submissions in disposable Chromium Web Workers.
No access to host Python, reference implementations or expected outputs in the worker.
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

from .code_challenge import TASKS, parse, prompt
from .code_oracles import examples

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / ".tools/wasmjudge/node_modules/pyodide"
ORIGIN = "https://judge.invalid/"
TYPES = {
    "pyodide.js": "application/javascript",
    "pyodide.asm.js": "application/javascript",
    "pyodide.asm.wasm": "application/wasm",
    "python_stdlib.zip": "application/zip",
    "pyodide-lock.json": "application/json",
}
CSP = "default-src 'none'; script-src 'self' 'unsafe-eval' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self';"
WORKER = """
importScripts('/pyodide.js');
(async()=>{
 const runtime=await loadPyodide({indexURL:'https://judge.invalid/',stdout:()=>{},stderr:()=>{}});
 self.onmessage=event=>{
   const {src,inputs,runner}=event.data;
   runtime.globals.set('_source',src);
   runtime.globals.set('_args_json',JSON.stringify(inputs));
   try {
     const result=runtime.runPython(runner);
     self.postMessage({data:JSON.parse(result)});
   } catch (error) { self.postMessage({error:'execution failure'}); }
 };
 self.postMessage({ready:true});
})().catch(error=>self.postMessage({boot:String(error)}));
"""
RUNNER = """
import json
def _evaluate(src,inputs):
    ns={}
    try:
        exec(compile(src,'<model>','exec'),ns)
        solve=ns['solve']
    except BaseException as e:
        return [{'error':type(e).__name__}]
    out=[]
    for args in inputs:
        try:
            x=solve(*args)
            if type(x) not in (bool,int,str,list) or (type(x)==list and any(type(n) not in (int,str) for n in x)):
                out.append({'error':'wrong return type'})
            elif type(x) in (list,str) and len(x)>8192:
                out.append({'error':'oversized result'})
            else:
                out.append({'value':x})
        except BaseException as e:
            out.append({'error':type(e).__name__})
    return json.dumps(out,allow_nan=False)
_evaluate(_source,json.loads(_args_json))
"""
LAUNCH = """
({src,inputs,runner,ms})=>new Promise((resolve,reject)=>{
 const w=new Worker('/judge.js');
 let running=false;
 let timer=setTimeout(()=>end(null,'worker startup timeout'),45000);
 function end(result,err){
   clearTimeout(timer);
   w.terminate();
   if(err)reject(new Error(err));else resolve(result);
 }
 w.onerror=e=>end(null,e.message||'worker crashed');
 w.onmessage=e=>{
    const m=e.data;
    if(m.boot)return end(null,m.boot);
    if(m.ready&&!running){
       running=true;
       clearTimeout(timer);
       timer=setTimeout(()=>end({error:'timeout'}),ms);
       w.postMessage({src,inputs,runner});
    }else end(m);
 };
})
"""


def intercept(route):
    url = route.request.url
    headers = {"Content-Security-Policy": CSP, "Cache-Control": "no-store"}
    if url == ORIGIN:
        route.fulfill(
            body="<!doctype html><title>Offline judge</title>", content_type="text/html", headers=headers
        )
    elif url == ORIGIN + "judge.js":
        route.fulfill(body=WORKER, content_type="application/javascript", headers=headers)
    elif url.startswith(ORIGIN) and url[len(ORIGIN) :] in TYPES:
        asset = url[len(ORIGIN) :]
        route.fulfill(path=ASSETS / asset, content_type=TYPES[asset], headers=headers)
    else:
        route.abort()


def execute(browser, src, inputs, ms=3000):
    if len(src) > 32768 or not inputs or len(inputs) > 1024:
        raise ValueError("unexpected submission size")
    context = browser.new_context(service_workers="block", offline=True, accept_downloads=False)
    try:
        context.route("**/*", intercept)
        page = context.new_page()
        page.goto(ORIGIN)
        return page.evaluate(LAUNCH, dict(src=src, inputs=inputs, runner=RUNNER, ms=ms))
    finally:
        context.close()


def same(expected, actual):
    return (
        type(actual) is type(expected)
        and actual == expected
        and (
            type(expected) is not list
            or all(type(x) is type(y) for x, y in zip(actual, expected, strict=True))
        )
    )


def check(browser, answer, tests):
    parsed = parse(answer)
    record = dict(
        submission=sha256(answer.encode()).hexdigest(), status=parsed, total=len(tests), passed=0
    )
    if parsed != "requires_judge":
        return record
    m = re.search(r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}", answer, re.S | re.I)
    src = m[1] if m else answer.strip()
    result = execute(browser, src, [args for args, _ in tests])
    if result.get("error"):
        record.update(status=result["error"])
        return record
    rows = result["data"]
    if len(rows) != len(tests):
        if len(rows) == 1 and "error" in rows:
            record.update(status="initialization", error=rows[0]["error"])
            return record
        raise ValueError("incomplete worker result")
    record["status"] = "small_cases_passed"
    for (args, expected), row in zip(tests, rows, strict=True):
        if same(expected, row.get("value")):
            record["passed"] += 1
        elif "counterexample" not in record:
            record.update(
                status="runtime" if "error" in row else "wrong",
                counterexample=dict(inputs=args, expected=expected, observed=row),
            )
    return record


def run(path, seed=1729):
    from playwright.sync_api import sync_playwright

    data = json.loads(path.read_text(encoding="utf8"))
    if [r["question"] for r in data["cases"]] != [prompt(t) for t in TASKS]:
        raise ValueError("questions do not match the frozen challenge")
    version = json.loads((ASSETS / "package.json").read_text(encoding="utf8"))["version"]
    if version != "0.27.7":
        raise ValueError("expected Pyodide 0.27.7")
    report = dict(pyodide=version, seed=seed, sha256=data["sha256"], cases=[])
    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            control = execute(browser, "def solve(x):\n    return x+1", [[4]])
            if control != {"data": [{"value": 5}]}:
                raise RuntimeError("judge control failed")
            for i, row in enumerate(data["cases"]):
                result = check(browser, row["answer"], list(examples(i, seed=seed)))
                report["cases"].append(result)
                print(i, result["status"], result["passed"], result["total"], flush=True)
        finally:
            browser.close()
    report["small_cases_passed"] = sum(r["status"] == "small_cases_passed" for r in report["cases"])
    report["complexity_verified"] = False
    report["independent_pass_upper_bound"] = report["small_cases_passed"] / len(TASKS)
    out = path.with_name("judged_" + path.name)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("report", type=Path)
    run(ap.parse_args().report)
