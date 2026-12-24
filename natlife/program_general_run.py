"""Freeze single submissions, run the offline development suite, and audit receipts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations

import torch

from .construct_eval import clean
from .continual import digest
from .program_binder_run import TrainingScreen, forms
from .program_general import Generator
from .program_general_course import AXES, IGNORE
from .program_general_eval import AUTHOR, LABELS, PRODUCTS, questions, vectors
from .program_general_fit import MODEL, REPORT as FIT, save_new, setup, sources, training_data
from .program_general_worker import admission, browser, rss_mib, worker
from .program_provenance import fingerprint
from .program_semantic_fit import RESULTS, ROOT, STORE, check, stamped

FIRST_SEAL = STORE / "program_general_seal.json"
FIRST_RECEIPT = STORE / "program_general_receipt.json"
FIRST_SHA = "286286b9a396443b20b33be581c4d56b1b91e55c9944c7b155ecfbba0d3d23ac"
SEAL = STORE / "program_general_seal_v2.json"
RECEIPT = STORE / "program_general_receipt_v2.json"
REPORT = RESULTS / "program_general_execution.json"
BRANCHES = ("local", "suffix", "whole", "heap_only", "no_coupon", "no_history")
CHUNK = 16
EXTRA = ("program_general_eval.py", "program_general_run.py", "program_general_worker.py", "wasm_judge.py",
         "program_binder_run.py", "construct_eval.py", "construct_structure.py", "construct_flow.py",
         "program_actions_run.py", "program_actions.py", "program_provenance.py", "induction_audit.py",
         "order_concepts.py")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def manifest(texts, engine):
    fit = load(FIT)
    check(fit["weights"] == digest(MODEL) and fit["source"] == sources(), "fit drift")
    files = {**sources(), **{name: digest(ROOT / name) for name in EXTRA}}
    assets = {name: digest(engine.ASSETS / name) for name in [*engine.TYPES, "package.json"]}
    return dict(source=files, pyodide=assets, model=fit["weights"], training=digest(FIT),
                texts=stamped(texts), protocol=stamped(LABELS), branches=list(BRANCHES))


def generate(texts):
    package = torch.load(MODEL, weights_only=True, map_location="cpu")
    answers = {}
    for branch in BRANCHES:
        model = Generator(package, branch)
        answers[branch] = []
        for text in texts:
            answer, fields = model.generate(text)
            answers[branch].append(dict(question_sha256=fingerprint(text), answer=answer, fields=fields))
    return answers


def check_first(info, answers):
    """Preserve the aborted run. A fresh reproduction need not have its files."""
    if not (FIRST_SEAL.exists() or FIRST_RECEIPT.exists()):
        return
    check(digest(FIRST_SEAL) == FIRST_SHA, "initial seal drift")
    previous = load(FIRST_SEAL)
    original = previous["manifest"]
    check(load(FIRST_RECEIPT) == dict(seal=FIRST_SHA, manifest=stamped(original)), "initial receipt drift")
    updated = {**original["source"], "program_general_run.py": info["source"]["program_general_run.py"]}
    check(dict(original, source=updated) == info, "protocol changed since first seal")
    check(stamped(previous["answers"]) == stamped(answers), "initial submissions differ")


def seal(texts, engine):
    check(not SEAL.exists() and not RECEIPT.exists() and not REPORT.exists(), "already sealed")
    info = manifest(texts, engine)
    answers = generate(texts)
    check(info == manifest(texts, engine), "changed during generation")
    check_first(info, answers)
    stamp = save_new(SEAL, dict(manifest=info, answers=answers))
    save_new(RECEIPT, dict(seal=stamp, manifest=stamped(info)))
    print("sealed", stamp, flush=True)


def verify(texts, engine, replay):
    info = manifest(texts, engine)
    stamp = digest(SEAL)
    check(load(RECEIPT) == dict(seal=stamp, manifest=stamped(info)), "receipt drift")
    frozen = load(SEAL)
    check(frozen["manifest"] == info and tuple(frozen["answers"]) == BRANCHES, "manifest drift")
    answers = frozen["answers"]
    check_first(info, answers)
    for rows in answers.values():
        check([x["question_sha256"] for x in rows] == list(map(fingerprint, texts)), "question drift")
    if replay:
        check(answers == generate(texts), "regenerated submissions differ")
    return stamp, info, answers


def lesson_key(fields):
    graph, target, coupon, exact, history = fields
    if not coupon:
        check(exact == IGNORE, "unmasked exact field without coupon")
        exact = 0
    return graph, target, coupon, exact, history


def screen(texts):
    records, local, whole = training_data()
    check(stamped((records, local, whole)) == load(FIT)["data"], "teaching corpus drift")
    check(not set(LABELS).intersection(dict(records)), "overlapping assignments")
    check(all(not (f[0] and (f[2] or f[4])) and not (f[2] and f[4]) for f, _ in records),
          "state or product provided to DAG")
    check(all(f[0] and f[2] and f[4] for f in LABELS), "incomplete transfer condition")
    # Local language labels have no attached code. Associate with an already
    # screened program only for inclusion in the canonical question screen.
    programs = dict(records)
    items = [(q, programs[lesson_key(f)], "whole") for q, f in whole]
    items.extend((q, records[0][1], "clause") for q, _ in local)
    origin = TrainingScreen(items)
    check(not any(origin.check(q, q, "")["overlap"] for q in texts), "prompt overlap")
    return origin


def judge_chunk(path, stamp, suite_hash, jobs, tests, texts, origin, engine):
    rows, sampled = [], [rss_mib()]
    with browser(engine) as isolated:
        for i, answer in jobs:
            result = engine.check(isolated, answer, tests[i])
            rows.append(dict(**result, index=i, question_sha256=fingerprint(texts[i]), answer=answer,
                             static=clean(answer), origin=origin.check(texts[i], texts[i], answer)))
            sampled.append(rss_mib())
            check(sampled[-1] < 2900, "worker memory budget")
    save_new(path, dict(seal=stamp, suite=suite_hash, rows=rows, sampled_mib=max(sampled)))


def validate(row, key, texts, tests, origin):
    i, answer = key
    allowed = admission(answer)
    check(row["answer"] == answer and row["submission"] == fingerprint(answer)
          and row["index"] == i and row["question_sha256"] == fingerprint(texts[i])
          and row["origin"] == origin.check(texts[i], texts[i], answer)
          and row["static"] == clean(answer) and row["total"] == len(tests[i])
          and 0 <= row["passed"] <= row["total"]
          and (row["status"] == "small_cases_passed") == (row["passed"] == row["total"])
          and (row["status"] in {"small_cases_passed", "wrong", "runtime", "timeout", "initialization",
                                 "execution failure"} if allowed == "requires_judge"
               else row["status"] == allowed and row["passed"] == 0), "invalid judgment")
    if row["status"] in ("wrong", "runtime"):
        case = row["counterexample"]
        check((case["inputs"], case["expected"]) in tests[i], "unknown counterexample")


def execute(stamp, texts, answers, origin, engine, audit):
    # No expected output or test vector is built before verifying the receipt.
    tests = vectors()
    check(len(tests) == len(texts), "suite length")
    check(len({stamped([x for x, _ in rows]) for rows in tests}) == 1, "different inputs")
    suite_hash = stamped(tests)
    keys = list(dict.fromkeys((i, row["answer"]) for rows in answers.values() for i, row in enumerate(rows)))
    verdicts, logs, memory = {}, {}, []
    for index in range(0, len(keys), CHUNK):
        path = STORE / f"program_general_judged_v2_{index:03}.json"
        jobs = keys[index:index+CHUNK]
        if not audit and not path.exists():
            judge_chunk(path, stamp, suite_hash, jobs, tests, texts, origin, engine)
        part = load(path)
        check(part["seal"] == stamp and part["suite"] == suite_hash, "invalid batch")
        logs[path.name] = digest(path)
        memory.append(part["sampled_mib"])
        for job, result in zip(jobs, part["rows"], strict=True):
            validate(result, job, texts, tests, origin)
            verdicts[job] = result
        if not audit:
            print("verified", len(verdicts), "of", len(keys), "rss sample MiB", max(memory), flush=True)
    return verdicts, logs, suite_hash, max(memory)


def passing(row):
    return row["status"] == "small_cases_passed" and row["static"] and not row["origin"]["overlap"] and bool(
        forms(row["answer"]))


def paired(labels, correct):
    result = {}
    for axis, name in enumerate(AXES):
        pairs = [(i, j) for i, j in combinations(range(len(labels)), 2)
                 if labels[i][axis] != labels[j][axis] and
                 labels[i][:axis]+labels[i][axis+1:] == labels[j][:axis]+labels[j][axis+1:]]
        if pairs:
            result[name] = dict(pairs=len(pairs), both=sum(correct[i] and correct[j] for i, j in pairs))
    return result


def summary(outputs, verdicts, start, labels):
    indices = range(start, start+len(labels))
    rows = [verdicts[i, outputs[i]["answer"]] for i in indices]
    predicted = [tuple(outputs[i]["fields"]) for i in indices]
    good = [passing(row) for row in rows]
    exact = [x == y for x, y in zip(predicted, labels, strict=True)]
    stats = dict(items=len(rows), passed=sum(r["status"] == "small_cases_passed" for r in rows),
                 screened=sum(good), matched=sum(r["passed"] for r in rows), cases=sum(r["total"] for r in rows),
                 overlap=sum(r["origin"]["overlap"] for r in rows), static=sum(r["static"] for r in rows),
                 status=dict(Counter(r["status"] for r in rows)), all_fields=sum(exact),
                 by_axis={name: sum(x[i] == y[i] for x, y in zip(predicted, labels, strict=True))
                          for i, name in enumerate(AXES)},
                 correct_fields_but_failed=sum(x and not y for x, y in zip(exact, good, strict=True)))
    if start:
        stats["single_change"] = paired(labels, good)
    else:
        stats["both_of_four_pairs"] = sum(a and b for a, b in zip(good[::2], good[1::2], strict=True))
        stats["same_task_both_wordings"] = sum(
            ok and passing(verdicts[i, outputs[i]["answer"]])
            for ok, i in zip(good, (len(AUTHOR)+PRODUCTS.index(f) for f in labels), strict=True))
    return stats


def judge(texts, engine, audit):
    check(audit or not REPORT.exists(), "already complete, use audit")
    stamp, info, answers = verify(texts, engine, audit)
    origin = screen(texts)
    verdicts, logs, suite_hash, memory = execute(stamp, texts, answers, origin, engine, audit)
    groups = {}
    for tag, start, labels in (("other_author", 0, LABELS[:len(AUTHOR)]), ("recombined", len(AUTHOR), PRODUCTS)):
        groups[tag] = {name: summary(output, verdicts, start, labels) for name, output in answers.items()}
        print(tag, {k: s["screened"] for k, s in groups[tag].items()}, flush=True)
    report = dict(protocol="Development only. Elementary Dijkstra constraints transferred to bare DAG lessons. "
                 "The same eight meanings recur among the 32 recombinations. No pooling.",
                  attempts=1, complexity_checked=False, pyodide="0.27.7", manifest=info, seal=stamp,
                  submissions=stamped(answers), distinct_jobs=len(verdicts), sampled_rss_mib=memory,
                  vectors=suite_hash, judgments=logs, groups=groups)
    check(verify(texts, engine, False)[0] == stamp, "changed seal")
    if audit:
        check(load(REPORT) == report, "report drift")
        print("audit OK", digest(REPORT))
    else:
        print("saved", save_new(REPORT, report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "audit", "all"))
    step = parser.parse_args().step
    setup()
    engine = worker()
    texts = questions()
    if step in ("seal", "all"):
        seal(texts, engine)
    if step != "seal":
        judge(texts, engine, step == "audit")


if __name__ == "__main__":
    main()
