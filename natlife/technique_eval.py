"""Same procedures, new statements. This measures retention, never unseen solutions."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch
from playwright.sync_api import sync_playwright

from .code_challenge import prompt
from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .technique_transfer import PROMPTS
from .wasm_judge import check


@torch.inference_mode()
def run(name):
    torch.set_num_threads(2)
    path = ROOT / "adapters" / f"{name}.pt"
    stats = json.loads((ROOT / "results" / f"train_{name}.json").read_text(encoding="utf8"))
    if digest(path) != stats["sha256"]:
        raise ValueError("wrong weights")
    model = load_contextual(path)
    requests = [(key, i, prompt(s)) for key, q in PROMPTS.items() for i, s in enumerate(q)]
    outputs = []
    for start in range(0, len(requests), 8):
        outputs.extend(model.generate([x[-1] for x in requests[start : start + 8]]))
    # Generation is complete before the evaluation labels enter this process.
    from .technique_practice import examples, samples

    keys = {k: code for q, code, k in samples()}
    if keys.keys() != PROMPTS.keys():
        raise ValueError("unexpected procedure inventory")
    cases = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            control = check(browser, "def solve(a):\n    return a+a", [([3], 6)])
            if control["status"] != "small_cases_passed":
                raise RuntimeError(control)
            for (key, index, statement), (answer, ended) in zip(requests, outputs, strict=True):
                result = check(browser, answer, examples(keys[key]))
                result.update(
                    key=key,
                    procedure_seen=name != "n1_delta"
                    and not (name in ("n1_linked", "n1_duplex") and key == "technique_mirror_tail"),
                    rewrite=index,
                    ended=ended,
                    exact=answer.strip() == keys[key].strip(),
                    statement=sha256(statement.encode()).hexdigest(),
                )
                cases.append(result)
                print(key, index, result["status"], result["passed"], flush=True)
        finally:
            browser.close()
    hits = Counter(x["key"] for x in cases if x["status"] == "small_cases_passed")
    report = dict(
        name=name,
        sha256=stats["sha256"],
        rewrites=digest(ROOT / "technique_transfer.py"),
        training_source=name not in ("n1_delta", "n1_linked", "n1_duplex"),
        training_count=sum(c["procedure_seen"] for c in cases),
        seen_passes=sum(c["procedure_seen"] and c["status"] == "small_cases_passed" for c in cases),
        excluded=["technique_mirror_tail"] if name in ("n1_linked", "n1_duplex") else [],
        attempts=1,
        signals_only=True,
        total=len(cases),
        exact=sum(x["exact"] for x in cases),
        both=sum(n == 2 for n in hits.values()),
        summary=Counter(x["status"] for x in cases),
        cases=cases,
    )
    (ROOT / "results" / f"{name}_technique.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(report["summary"], report["both"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_delta", "n1_phases", "n1_variety", "n1_linked", "n1_duplex"))
    run(**vars(p.parse_args()))
