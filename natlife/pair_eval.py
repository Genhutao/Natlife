"""One offline execution per withheld program. No test vectors in any decoder call."""

import argparse
import json
from collections import Counter
from random import Random

import torch

from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest
from .pair_train import MODES
from .paired_programs import examples
from .paired_verify import fingerprint


@torch.inference_mode()
def run(name, seed=4312):
    from playwright.sync_api import sync_playwright

    from .wasm_judge import check

    torch.set_num_threads(2)
    trained = json.loads((ROOT / "results" / f"train_{name}.json").read_text(encoding="utf8"))
    checkpoint = ROOT / "adapters" / (name + ".pt")
    path = ROOT / "results" / (name + "_pairs.json")
    if digest(checkpoint) != trained["sha256"]:
        raise ValueError("model mismatch")
    model = load_contextual(checkpoint)
    rows = list(examples())
    ref = json.loads((ROOT / "results/paired_corpus.json").read_text(encoding="utf8"))
    if ref["sha256"] != fingerprint(rows) or ref["failures"]:
        raise ValueError("invalid evaluation split")
    held = [x for x in rows if x.heldout]
    seen = (
        {x.source for x in rows if not x.heldout}
        if name in ("n1_delta", "n1_pairs", "n1_phases", "n1_variety", "n1_linked", "n1_duplex")
        else set()
    )
    if name in ("n1_phases", "n1_variety", "n1_linked", "n1_duplex"):
        if name in ("n1_variety", "n1_linked", "n1_duplex"):
            from .variety_corpus import prepare as preparations
        else:
            from .phase_train import preparations
        replay, _, _, new = (
            preparations(linked=True) if name in ("n1_linked", "n1_duplex") else preparations()
        )
        seen.update(code for _, code, _ in replay + new)
        if any(r.source in seen for r in held):
            raise ValueError("reserved source in phases training")
    local = Random(seed)
    selected = [local.randrange(len(x.questions)) for x in held]
    prompts = [q for row in held for q in row.questions]
    outputs = []
    for i in range(0, len(prompts), 10):
        outputs.extend(model.generate(prompts[i : i + 10]))
    cases = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            control = check(browser, "def solve(a):\n    return a + 3", [([7], 10)])
            if control["status"] != "small_cases_passed":
                raise RuntimeError(control)
            pos = 0
            for index, (row, pick) in enumerate(zip(held, selected, strict=True)):
                group = outputs[pos : pos + len(row.questions)]
                pos += len(row.questions)
                answer, done = group[pick]
                stats = check(browser, answer, row.cases)
                stats.update(
                    ended=done,
                    verbatim=sum(int(ok and a == row.source) for a, ok in group),
                    selected=pick,
                    family=row.family,
                    first=row.first,
                    second=row.second,
                    from_course=answer in seen,
                )
                cases.append(stats)
                print(index, row.first, row.second, stats["status"], stats["passed"], flush=True)
            assert pos == len(outputs)
        finally:
            browser.close()
    report = dict(
        sha256=trained["sha256"],
        seed=seed,
        corpus=ref["sha256"],
        heldout_programs=len(held),
        attempts=1,
        exact_rewrites=sum(x["verbatim"] for x in cases),
        questions=len(prompts),
        complexity_verified=False,
        summary=Counter(x["status"] for x in cases),
        cases=cases,
    )
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(report["summary"], report["exact_rewrites"], report["questions"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "name", choices=(*MODES, "n1_planning", "n1_phases", "n1_variety", "n1_linked", "n1_duplex")
    )
    run(**vars(ap.parse_args()))
