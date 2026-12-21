"""Validate paired course inputs and reference programs on a disposable offline worker."""

import json
from dataclasses import asdict
from hashlib import sha256

from .concept_train import ROOT
from .paired_programs import examples


def fingerprint(rows):
    return sha256(
        json.dumps([asdict(row) for row in rows], ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def training():
    before = json.loads((ROOT / "results/paired_corpus.json").read_text(encoding="utf8"))
    rows = [row for row in examples() if not row.heldout]
    if not rows or before["failures"] or before["training_hash"] != fingerprint(rows):
        raise ValueError("unverified practice")
    return rows


def verify():
    from playwright.sync_api import sync_playwright

    from .algorithm_verify import DRIVER
    from .wasm_judge import execute

    rows = list(examples())
    fit = [row for row in rows if not row.heldout]
    test = [row for row in rows if row.heldout]
    if {x.source for x in fit} & {x.source for x in test}:
        raise ValueError("split collision")
    report = dict(
        sha256=fingerprint(rows),
        training_hash=fingerprint(fit),
        programs=len(rows),
        training=len(fit),
        heldout=len(test),
        questions=sum(len(r.questions) for r in rows),
        passed=0,
        total=sum(len(r.cases) for r in rows),
        failures=[],
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for start in range(0, len(rows), 8):
                batch = rows[start : start + 8]
                driver = "_programs=" + repr([x.source for x in batch]) + "\n" + DRIVER
                inputs = [[j, args] for j, row in enumerate(batch) for args, _ in row.cases]
                result = execute(browser, driver, inputs, ms=18000)
                if len(result.get("data", [])) != len(inputs):
                    raise RuntimeError(result.get("error", "worker length mismatch"))
                for case, got in enumerate(result["data"]):
                    j = inputs[case][0]
                    k = case - sum(len(row.cases) for row in batch[:j])
                    expected = batch[j].cases[k][1]
                    if json.dumps(expected, ensure_ascii=False, separators=(",", ":")) == got.get(
                        "value"
                    ):
                        report["passed"] += 1
                    else:
                        report["failures"].append([start + j, k, expected, got])
                print(start, report["passed"], len(report["failures"]), flush=True)
        finally:
            browser.close()
    (ROOT / "results/paired_corpus.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return report["passed"] == report["total"] and report["total"] > 0


if __name__ == "__main__":
    raise SystemExit(int(not verify()))
