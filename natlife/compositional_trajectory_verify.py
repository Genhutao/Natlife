"""Verify ONLY teaching programs with independent exhaustive tests in offline WASM.

The batch wrapper groups disjoint, source-generated training functions to reduce
the Pyodide boot cost. Generated submissions never use this wrapper.
"""

import json
from pathlib import Path

from . import compositional_stage_course as course
from .continual import digest
from .program_provenance import fingerprint

ROOT = Path(__file__).resolve().parent
VERIFIED = ROOT / "results/compositional_trajectory_verified.json"
FILES = ("compositional_trajectory_verify.py", "compositional_stage_course.py", "wasm_judge.py")


def teacher_rows():
    for spec in course.split(False):
        yield course.training_source(spec), course.statements(spec), course.examples(spec)


def manifest():
    rows = list(teacher_rows())
    return dict(
        files={name: digest(ROOT / name) for name in FILES},
        prompts=sum(len(texts) for _, texts, _ in rows),
        programs=len(rows),
        references=sum(len(tests) for _, _, tests in rows),
        stream=fingerprint(json.dumps(rows, ensure_ascii=False)),
        judge="0.27.7",
    )


def verified():
    summary = json.loads(VERIFIED.read_text(encoding="utf8"))
    if summary != dict(**manifest(), failures=0):
        raise ValueError("verify the training data before fitting")
    return summary


def batch(rows):
    chunks, names, inputs, expected = [], [], [], []
    for i, (source, _, tests) in enumerate(rows):
        if not source.startswith("def solve(") or source.count("def solve(") != 1:
            raise ValueError("unexpected teaching source")
        name = f"teacher_{i}"
        chunks.append(source.replace("def solve(", f"def {name}(", 1))
        names.append(name)
        for args, value in tests:
            inputs.append([i, *args])
            expected.append(value)
    chunks.append("def solve(i, *args):\n    return [" + ", ".join(names) + "][i](*args)")
    return "\n".join(chunks), inputs, expected


def verify():
    from playwright.sync_api import sync_playwright

    from . import wasm_judge
    from .induction_eval import commit

    info = manifest()
    version = json.loads((wasm_judge.ASSETS / "package.json").read_text(encoding="utf8"))["version"]
    if version != info["judge"]:
        raise ValueError("unexpected Pyodide version")
    rows = list(teacher_rows())
    count = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for start in range(0, len(rows), 16):
                program, inputs, expected = batch(rows[start : start + 16])
                results = wasm_judge.execute(browser, program, inputs)
                if "data" not in results or any(
                    not wasm_judge.same(ref, item.get("value"))
                    for ref, item in zip(expected, results["data"], strict=True)
                ):
                    raise ValueError(f"invalid teaching program in batch starting {start}")
                count += len(expected)
                print("training vectors verified", count, flush=True)
        finally:
            browser.close()
    if count != info["references"] or info != manifest() or not count:
        raise ValueError("verification incomplete or training data changed")
    print(commit(VERIFIED, dict(**info, failures=0)))


if __name__ == "__main__":
    verify()
