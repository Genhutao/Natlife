"""Verify sliding-window teaching streams before structural generalization tests."""

import json

from . import compositional_trajectory_windows as course
from .compositional_trajectory_verify import ROOT, batch
from .continual import digest
from .program_provenance import fingerprint

VERIFIED = ROOT / "results/compositional_trajectory_windows_verified.json"
FILES = (
    "compositional_trajectory_validate.py",
    "compositional_trajectory_windows.py",
    "compositional_trajectory_verify.py",
    "wasm_judge.py",
)


def teaching():
    return [
        (course.teaching_source(s), course.descriptions(s), course.vectors(s, 3271))
        for s in course.split(False)
    ]


def evidence(rows):
    return dict(
        files={name: digest(ROOT / name) for name in FILES},
        prompts=sum(len(q) for _, q, _ in rows),
        programs=len(rows),
        references=sum(len(tests) for _, _, tests in rows),
        stream=fingerprint(json.dumps(rows, ensure_ascii=False)),
        judge="0.27.7",
    )


def verified():
    info = json.loads(VERIFIED.read_text(encoding="utf8"))
    if info != dict(**evidence(teaching()), failures=0):
        raise ValueError("unverified window training stream")
    return info


def main():
    from playwright.sync_api import sync_playwright

    from . import wasm_judge
    from .induction_eval import commit

    rows = teaching()
    before = evidence(rows)
    version = json.loads((wasm_judge.ASSETS / "package.json").read_text(encoding="utf8"))["version"]
    if version != before["judge"]:
        raise ValueError("wrong offline runtime")
    count = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for first in range(0, len(rows), 16):
                code, args, targets = batch(rows[first : first + 16])
                data = wasm_judge.execute(browser, code, args)
                if "data" not in data or not all(
                    wasm_judge.same(x, y.get("value"))
                    for x, y in zip(targets, data["data"], strict=True)
                ):
                    raise ValueError(f"validation failed in training batch {first}")
                count += len(targets)
                print("verified", count, flush=True)
        finally:
            browser.close()
    if count != before["references"] or before != evidence(teaching()) or not count:
        raise ValueError("invalid training stream")
    print(commit(VERIFIED, dict(**before, failures=0)), flush=True)


if __name__ == "__main__":
    main()
