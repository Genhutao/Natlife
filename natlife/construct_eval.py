"""One frozen submission per task. Judge exclusively inside the existing offline Pyodide worker."""

import argparse
import json
import time
from collections import Counter
from random import Random

import torch

from .concept_train import ROOT
from .construct_decode import load_construct
from .construct_flow import read_before_write
from .construct_structure import code_shape
from .continual import digest
from .program_provenance import Provenance, fingerprint, known


def save(name, data):
    dest = ROOT / "results" / ("construct_" + name + ".json")
    temp = dest.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(dest)
    return digest(dest)


def summary(rows):
    return dict(total=len(rows), status=Counter(row["status"] for row in rows),
                passed=sum(row["status"] == "small_cases_passed" for row in rows),
                parseable=sum(row["status"] not in ("syntax", "missing") for row in rows),
                static_clean=sum(row["static"] for row in rows),
                samples_passed=sum(row["passed"] for row in rows), samples=sum(row["total"] for row in rows),
                changed_by_heads=sum(row.get("diag", {}).get("changed_by_heads", False) for row in rows),
                selected_edits=Counter(row["diag"]["selected_edit"] for row in rows
                                       if row.get("diag", {}).get("selected_edit")),
                unmatched_passes=sum(row["status"] == "small_cases_passed" and not row["origin"]["overlap"]
                                     for row in rows))


def clean(answer):
    return code_shape(answer).valid and not read_before_write(answer)


def judge(submissions, info, suite, source):
    from playwright.sync_api import sync_playwright
    from . import wasm_judge

    version = json.loads((wasm_judge.ASSETS / "package.json").read_text(encoding="utf8"))["version"]
    if version != "0.27.7":
        raise ValueError("unexpected Pyodide version")
    audit = Provenance(known("n1_duplex"))
    info.update(pyodide=version, attempts=1, complexity_checked=False, source=source,
                training_statements=audit.count, training_programs=len(audit.exact))
    rows = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            if wasm_judge.execute(browser, "def solve(x):\n    return x*x", [[7]]) != {"data": [{"value": 49}]}:
                raise RuntimeError("worker control failed")
            for output, (text, prompt, tests, extra) in zip(submissions, suite, strict=True):
                if output["question_sha256"] != fingerprint(prompt) or not tests:
                    raise ValueError("unexpected question or missing test vector")
                result = wasm_judge.check(browser, output["answer"], tests)
                if result["submission"] != fingerprint(output["answer"]):
                    raise RuntimeError("submission changed")
                origin = audit.check(text, prompt, output["answer"])
                rows.append(dict(**result, **output, **extra, origin=origin, static=clean(output["answer"])))
                print(len(rows), result["status"], result["passed"], "/", result["total"], flush=True)
        finally:
            browser.close()
    info.update(summary=summary(rows), cases=rows)


def previous(suite, parent):
    old = json.loads((ROOT / "results/program_n1_duplex.json").read_text(encoding="utf8"))
    if old["sha256"] != parent or old["seed"] != 1729 or old["attempts"] != 1:
        raise ValueError("cannot compare different baseline")
    rows = []
    lookup = Provenance(known("n1_duplex"))
    for row, (q, p, tests, _) in zip(old["original"]["cases"] + old["held_out"]["cases"], suite, strict=True):
        if (fingerprint(p) != row["question_sha256"] or fingerprint(row["answer"]) != row["submission"]
                or row["total"] != len(tests)):
            raise ValueError("mismatched previous run")
        rows.append(dict(**row, static=clean(row["answer"]), origin=lookup.check(q, p, row["answer"])))
    return summary(rows)


def evaluate(group, baseline=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    model, meta = load_construct()
    if baseline and group != "pairs":
        raise ValueError("original baseline already has stored responses")
    mode = group + ("_duplex" if baseline else "")
    info = dict(sha256=meta["sha256"] if not baseline else meta["parent"], parent=meta["parent"],
                training_manifest=meta["stream"], width=model.width,
                code={name: digest(ROOT / name) for name in
                      ("construct_decode.py", "construct_flow.py", "construct_eval.py", "wasm_judge.py")})
    if group == "challenge":
        from .code_challenge import TASKS, prompt
        from .unseen_challenge import TASKS as held
        prompts = [prompt(task) for task in list(TASKS) + list(held)]
        info.update(seed=1729, task_set="original and held_out")
    else:
        from .paired_programs import examples
        from .paired_verify import fingerprint as corpus_hash
        rows = list(examples())
        ref = json.loads((ROOT / "results/paired_corpus.json").read_text(encoding="utf8"))
        if ref["sha256"] != corpus_hash(rows) or ref["failures"]:
            raise ValueError("unverified pair corpus")
        reserved = [row for row in rows if row.heldout]
        rng = Random(4312)
        picks = [rng.randrange(len(row.questions)) for row in reserved]
        prompts = [row.questions[i] for row, i in zip(reserved, picks, strict=True)]
        info.update(seed=4312, task_set="held-out combinations", corpus=ref["sha256"])
    outputs = []
    for start_id in range(0, len(prompts), 4):
        batch = prompts[start_id:start_id + 4]
        group_output = ([(s, e, {}) for s, e in model.duplex.generate(batch)]
                        if baseline else model.generate(batch))
        for text, (answer, eos, diag) in zip(batch, group_output, strict=True):
            outputs.append(dict(question_sha256=fingerprint(text), answer=answer, eos=eos, diag=diag))
        print("generated", len(outputs), round(time.monotonic() - start, 1), flush=True)
    # Seal the actual one-shot submissions before loading any judge, inspecting labels or auditing origins.
    source = save(mode + "_sealed", dict(**info, submissions=outputs))
    if group == "challenge":
        from .code_oracles import examples as original_examples
        from .unseen_challenge import examples as new_examples
        suite = [(task, prompt(task), list(generator(i, seed=1729)), dict(group=label, index=i))
                 for label, tasks, generator in (("original", TASKS, original_examples),
                                                ("held_out", held, new_examples))
                 for i, task in enumerate(tasks)]
        info["duplex_baseline"] = previous(suite, meta["parent"])
    else:
        seen = {src for _, src, _ in known("n1_duplex")}
        if any(r.source in seen for r in reserved):
            raise ValueError("reserved program seen in training")
        suite = [(r.questions[i], r.questions[i], r.cases, dict(family=r.family, selected=i, index=j))
                 for j, (r, i) in enumerate(zip(reserved, picks, strict=True))]
    judge(outputs, info, suite, source)
    info["elapsed"] = round(time.monotonic() - start, 1)
    if group == "challenge":
        info["by_split"] = {s: summary([row for row in info["cases"] if row["group"] == s])
                            for s in ("original", "held_out")}
        info["independent_upper_bound"] = info["summary"]["unmatched_passes"] / len(outputs)
    save(mode, info)
    print(info["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["challenge", "pairs"])
    ap.add_argument("--baseline", action="store_true")
    evaluate(**vars(ap.parse_args()))
