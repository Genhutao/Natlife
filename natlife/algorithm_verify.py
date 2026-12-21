"""Verify authored training targets in offline Pyodide before using their labels.

Small groups of reviewed teaching programs can share a disposable worker.
Independent model submissions still use the original, single-program judge.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

from playwright.sync_api import sync_playwright

from . import algorithm_lessons
from .concept_train import ROOT
from .wasm_judge import execute

# Executed only in the offline worker, with no expected answers. Serialize the result as
# text because some lessons return nested lists outside the challenge API's flat schema.
DRIVER = """
import json
def solve(index,args):
    ns={}
    exec(compile(_programs[index],'<lesson>','exec'),ns)
    def valid(v):
        return v is None or type(v) in (int,bool,str) or type(v) is list and all(valid(e) for e in v)
    result=ns['solve'](*args)
    if not valid(result):
        raise TypeError("unsupported result")
    return json.dumps(result,ensure_ascii=False,separators=(',',':'))
"""


def corpus(course=algorithm_lessons):
    programs = {}
    stream = sha256()
    count = 0
    for prompt, program, family in course.samples():
        stream.update(json.dumps([prompt, program, family], ensure_ascii=False).encode())
        count += 1
        programs[program] = family
    return programs, count, stream.hexdigest()


def verify(seed=412, contest=False, technique=False, series=None):
    filename = "algorithm_corpus.json"
    if series:
        from importlib import import_module

        if series not in ("network", "range", "language"):
            raise ValueError("unknown lesson stream")
        course = import_module(f".{series}_lessons", __package__)
        filename = series + "_corpus.json"
    elif technique:
        from . import technique_practice as course

        filename = "technique_corpus.json"
    elif contest:
        filename = "contest_corpus.json"
        from . import contest_practice as course
    else:
        course = algorithm_lessons
    programs, n, fingerprint = corpus(course)
    totals = Counter(questions=n)
    by_family = {}
    failures = []
    pairs = list(programs.items())
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for start in range(0, len(pairs), 8):
                block = pairs[start : start + 8]
                driver = "_programs=" + repr([code for code, name in block]) + "\n" + DRIVER
                lessons = [course.examples(code, seed) for code, name in block]
                inputs = [[i, args] for i, rows in enumerate(lessons) for args, _ in rows]
                result = execute(browser, driver, inputs, ms=12000)
                rows = result.get("data", [])
                if len(rows) != len(inputs):
                    raise RuntimeError(result.get("error", "worker length mismatch"))
                offset = 0
                for index, ((code, name), vectors) in enumerate(zip(block, lessons, strict=True), start):
                    got = rows[offset : offset + len(vectors)]
                    offset += len(vectors)
                    if not vectors:
                        raise ValueError(f"no examples for {name}")
                    scores = [
                        json.dumps(want, ensure_ascii=False, separators=(",", ":")) == r.get("value")
                        for r, (args, want) in zip(got, vectors, strict=True)
                    ]
                    ok = bool(scores) and all(scores)
                    group = by_family.setdefault(name, Counter())
                    for counts in (totals, group):
                        counts["programs"] += 1
                        counts["accepted"] += int(ok)
                        counts["examples"] += len(vectors)
                        counts["passed"] += sum(scores)
                    if not ok:
                        bad = next(i for i, s in enumerate(scores) if not s)
                        failure = dict(
                            family=name, index=index, example=bad, expected=vectors[bad], got=got[bad]
                        )
                        print("mismatch", failure, flush=True)
                        failures.append(failure)
                    if (index + 1) % 24 == 0:
                        print(name, group, flush=True)
        finally:
            browser.close()
    report = dict(
        seed=seed, stream_sha256=fingerprint, totals=totals, families=by_family, failures=failures
    )
    print(totals, flush=True)
    (ROOT / "results" / filename).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return totals["programs"] > 0 and not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--contest", action="store_true")
    choices.add_argument("--technique", action="store_true")
    choices.add_argument("--series", choices=("network", "range", "language"))
    raise SystemExit(int(not verify(**vars(parser.parse_args()))))
