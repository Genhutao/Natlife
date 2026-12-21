"""Frozen combination tests. Keep the original hard benchmarks separate from this controlled task."""

import argparse
import json
import random
from collections import Counter
from hashlib import sha256

import torch
from playwright.sync_api import sync_playwright

from . import wasm_judge
from .code_challenge import prompt
from .compositional_code import load_contextual
from .concept_train import ROOT
from .continual import digest


def cases(seed, breadth=False, algorithms=False, planning=False):
    from .program_train import lesson_modules, split

    # Preserve probe order and selections for the first two modules.
    seq, window, *extra = lesson_modules(breadth, algorithms)
    modules = (window, seq, *extra)
    rng = random.Random(seed)
    old = set(p for q, p in split()[0])
    for module in modules:
        old.update(p for q, p, k in module.samples())
    if planning:
        from . import contest_practice

        old.update(p for q, p, k in contest_practice.samples())
    evaluation = []
    for module in modules:
        buckets = {}
        for question, program, family in module.samples(True):
            if program in old:
                raise ValueError("held-out program already in training")
            buckets.setdefault((program, family), []).append(question)
        for (target, family), phrases in buckets.items():
            if len(phrases) != 4:
                raise ValueError("unexpected number of phrasings")
            evaluation.append((module, family, target, phrases, rng.randrange(len(phrases))))
    return evaluation, old


@torch.inference_mode()
def run(name="n1_composition", seed=412):
    torch.set_num_threads(3)
    path = ROOT / "adapters" / (name + ".pt")
    checksum = digest(path)
    training = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8"))
    if checksum != training["sha256"]:
        raise ValueError("training identity mismatch")
    model = load_contextual(path)
    evaluation, old = cases(
        seed,
        name
        in (
            "n1_breadth",
            "n1_algorithms",
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
            "n1_duplex",
        ),
        name
        in (
            "n1_algorithms",
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
            "n1_duplex",
        ),
        name
        in (
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
            "n1_duplex",
        ),
    )
    if name in ("n1_pairs", "n1_delta", "n1_phases", "n1_variety", "n1_linked", "n1_duplex"):
        from .paired_verify import training as paired_course

        more = {item.source for item in paired_course()}
        if name in ("n1_variety", "n1_linked", "n1_duplex"):
            from .variety_corpus import prepare

            replay, _, _, expanded = prepare(linked=name in ("n1_linked", "n1_duplex"))
            old = {code for _, code, _ in replay}
            more.update(code for _, code, _ in expanded)
        elif name == "n1_phases":
            from .technique_practice import samples

            more.update(code for _, code, _ in samples())
        if any(code in more for _, _, code, _, _ in evaluation):
            raise ValueError("paired training included a comparison program")
        old.update(more)
    questions = [prompt(q) for _, _, _, variants, _ in evaluation for q in variants]
    generated = []
    for offset in range(0, len(questions), 16):
        generated.extend(model.generate(questions[offset : offset + 16]))
    report = dict(
        sha256=checksum,
        seed=seed,
        greedy=name != "n1_duplex",
        complexity_verified=False,
        functional_test="one preselected phrasing per withheld combination",
        n=len(evaluation),
        rephrases=len(questions),
        exact_strings=0,
        cases=[],
    )
    # Run once per solution. Three additional surface forms per task measure only exact match.
    pending = ROOT / "adapters" / (name + "_heldout.partial")
    if pending.exists():
        earlier = json.loads(pending.read_text(encoding="utf8"))
        if earlier["sha256"] == checksum and earlier["seed"] == seed:
            report = earlier
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            if wasm_judge.execute(browser, "def solve(n):\n    return n+2", [[9]]) != {
                "data": [{"value": 11}]
            }:
                raise RuntimeError("control failed")
            for i, (module, family, target, phrases, pick) in enumerate(evaluation):
                answer, finished = generated[4 * i + pick]
                if i < len(report["cases"]):
                    if answer != report["cases"][i]["answer"]:
                        raise ValueError("replay changed")
                    continue
                tests = module.examples(target, seed=seed)
                if not tests:
                    raise ValueError("empty oracle")
                result = wasm_judge.check(browser, answer, tests)
                count = sum(out == target and done for out, done in generated[4 * i : 4 * i + 4])
                result.update(
                    family=family,
                    answer=answer,
                    ended=finished,
                    prompt_sha256=sha256(prompt(phrases[pick]).encode()).hexdigest(),
                    seen=answer in old,
                    chosen=pick,
                    verbatim=count,
                )
                report["exact_strings"] += count
                report["cases"].append(result)
                print(i, family, count, result["status"], result["passed"], result["total"], flush=True)
                tmp = pending.with_suffix(".saving")
                tmp.write_text(json.dumps(report, ensure_ascii=False), encoding="utf8")
                tmp.replace(pending)
        finally:
            browser.close()
    report["tested"] = Counter(c["family"] for c in report["cases"])
    report["matched"] = Counter(
        c["family"] for c in report["cases"] if c["status"] == "small_cases_passed"
    )
    report["pass_upper_bound"] = sum(report["matched"].values()) / len(evaluation)
    print(report["exact_strings"], report["rephrases"], report["matched"], report["pass_upper_bound"])
    (ROOT / "results" / (name + "_combinations.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "name",
        nargs="?",
        choices=(
            "n1_composition",
            "n1_breadth",
            "n1_algorithms",
            "n1_planning",
            "n1_replay",
            "n1_pairs",
            "n1_delta",
            "n1_phases",
            "n1_variety",
            "n1_linked",
            "n1_duplex",
        ),
        default="n1_composition",
    )
    run(**vars(parser.parse_args()))
