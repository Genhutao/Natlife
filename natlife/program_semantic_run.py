"""One prediction per branch, judged only after all submissions have been sealed."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json

import torch

from .compositional_trajectory_transfer import isolated
from .construct_eval import clean
from .continual import digest
from .program_binder_run import TrainingScreen, forms, writer
from .program_provenance import fingerprint
from .program_semantic import Writer
from .program_semantic_course import lessons, teaching_program
from .program_semantic_eval import EXTERNAL, PRODUCTS, questions, vectors
from .program_semantic_fit import (
    ROOT, STORE, RESULTS, check, conf, reader_rows, save, sources, stamped,
)

SEAL = STORE / "program_semantic_seal.json"
RECEIPT = STORE / "program_semantic_receipt.json"
REPORT = RESULTS / "program_semantic_execution.json"
BASE = STORE / "program_semantic_v2.pt"
LOCAL = STORE / "program_semantic_local.pt"
TAGS = ("local", "pooled", "unrestricted", "without_resource", "without_monitor", "binder_d")
N = len(EXTERNAL)
CHUNK = 24


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def manifest(texts):
    extra = ("program_semantic_eval.py", "program_semantic_blind.py", "program_semantic_run.py",
             "program_semantic_local.py", "wasm_judge.py", "construct_eval.py", "program_binder_run.py",
             "compositional_trajectory_transfer.py", "program_provenance.py", "induction_audit.py")
    files = dict(sources(), **{p: digest(ROOT / p) for p in extra})
    data = {}
    for tag, model in (("v2", BASE), ("local", LOCAL)):
        path = RESULTS / f"program_semantic_training_{tag}.json"
        info = load(path)
        check(info["weights"] == digest(model), "model changed")
        check(all(files[k] == h for k, h in info["source"].items()), "teaching code changed")
        data[tag] = dict(model=digest(model), report=digest(path))
    data["binder_d"] = dict(model=digest(STORE / "program_binder_d.pt"),
                            report=digest(RESULTS / "program_binder_d_training.json"))
    return dict(source=files, assets=data, prompts=stamped(texts), tags=list(TAGS))


def generate(texts):
    # Receives only raw strings. No operation labels, vectors or reference code.
    saved = torch.load(BASE, weights_only=True, map_location="cpu")
    extra = torch.load(LOCAL, weights_only=True, map_location="cpu")
    local = Writer(dict(saved["fitted"], **extra))
    pooled = Writer(saved["fitted"])
    unrestricted = Writer(dict(saved["fitted"], **extra, **saved["simple"]))
    rows = {}
    for tag in TAGS[:-1]:
        model = {"unrestricted": unrestricted, "pooled": pooled}.get(tag, local)
        control = tag if tag.startswith("without") else None
        rows[tag] = [model.generate(q, control) for q in texts]
    rows["binder_d"] = [(item["answer"], None) for item in writer("d").generate(texts[:N])]
    return {t: [dict(question_sha256=fingerprint(q), answer=a, fields=f)
                for q, (a, f) in zip(texts, seq)] for t, seq in rows.items()}


def seal(texts):
    check(not SEAL.exists() and not RECEIPT.exists(), "already sealed")
    info = manifest(texts)
    answers = generate(texts)
    original = STORE / "program_semantic_initial_seal.json"
    if original.exists():
        receipt = load(STORE / "program_semantic_initial_receipt.json")
        check(digest(original) == receipt["seal"] and load(original)["answers"] == answers,
              "submission changed after vector preflight")
    check(info == manifest(texts), "drift during generation")
    stamp = save(SEAL, dict(manifest=info, answers=answers))
    save(RECEIPT, dict(seal=stamp, info=stamped(info)))
    print("sealed", stamp, flush=True)


def verify(texts, audit):
    info = manifest(texts)
    stamp = digest(SEAL)
    check(load(RECEIPT) == dict(seal=stamp, info=stamped(info)), "receipt changed")
    sealed = load(SEAL)
    answers = sealed["answers"]
    check(info == sealed["manifest"] and tuple(answers) == TAGS, "manifest changed")
    for tag, entries in answers.items():
        expected = texts[:N] if tag == "binder_d" else texts
        check([x["question_sha256"] for x in entries] == list(map(fingerprint, expected)), "prompt drift")
    if audit:
        check(generate(texts) == answers, "regeneration drift")
    return stamp, info, answers


def screen(texts):
    programs = {f: teaching_program(f) for f in lessons()}
    all_fields = EXTERNAL + PRODUCTS
    check(not set(all_fields).intersection(programs) and all(f[1] and f[3] for f in all_fields),
          "product in teaching set")
    whole, local = reader_rows()
    info = load(RESULTS / "program_semantic_training_v2.json")
    check(stamped((list(programs.items()), whole, local)) == info["data"], "corpus drift")
    check(stamped(local) == load(RESULTS / "program_semantic_training_local.json")["data"], "clause drift")
    items = [(q, programs[key], "single") for q, key in whole]
    # The phrase-only labels carry no program. Reuse a training source for text screening only.
    items.extend((q, next(iter(programs.values())), "phrase") for q, _ in local)
    origin = TrainingScreen(items)
    check(not any(origin.check(q, q, "")["canonical_question"] for q in texts), "prompt overlap")
    return origin


def run_judge(stamp, texts, answers, origin, audit):
    data = {f: vectors(f) for f in PRODUCTS}
    tests = [data[f] for f in EXTERNAL + PRODUCTS]
    check(len(set(stamped([args for args, _ in rows]) for rows in tests)) == 1, "input drift")
    check(all(any(x[1] != y[1] for x, y in zip(tests[i], tests[i+1])) for i in range(0, N, 2)),
          "indistinguishable pair")
    suite_hash = stamped(tests)
    keys = list(dict.fromkeys((i, x["answer"]) for branch in answers.values() for i, x in enumerate(branch)))
    results, logs = {}, {}
    for start in range(0, len(keys), CHUNK):
        chunk = keys[start:start+CHUNK]
        path = STORE / f"program_semantic_judged_{start:03}.json"
        if not audit and not path.exists():
            jobs = [dict(question_sha256=fingerprint(texts[i]), answer=a) for i, a in chunk]
            suite = [(texts[i], texts[i], tests[i], dict(index=i)) for i, a in chunk]
            with redirect_stdout(io.StringIO()):
                rows = isolated(jobs, suite, origin, stamp)
            save(path, dict(seal=stamp, vectors=suite_hash, rows=rows))
        part = load(path)
        check(part["seal"] == stamp and part["vectors"] == suite_hash, "verdict drift")
        logs[path.name] = digest(path)
        for key, row in zip(chunk, part["rows"], strict=True):
            i, a = key
            check(row["index"] == i and row["submission"] == fingerprint(a) and row["answer"] == a
                  and row["question_sha256"] == fingerprint(texts[i]) and row["total"] == len(tests[i])
                  and 0 <= row["passed"] <= row["total"] and row["static"] == clean(a)
                  and row["origin"] == origin.check(texts[i], texts[i], a)
                  and (row["status"] == "small_cases_passed") == (row["passed"] == row["total"]),
                  "invalid judgment")
            results[key] = row
        if not audit:
            print("verified", len(results), "/", len(keys), flush=True)
    return results, logs, suite_hash


def summarize(results, tag, outputs, start, labels):
    rows = [results[i, outputs[i]["answer"]] for i in range(start, start+len(labels))]
    good = [r["status"] == "small_cases_passed" for r in rows]
    out = dict(items=len(rows), cases=sum(r["total"] for r in rows), passed=sum(good),
               matched=sum(r["passed"] for r in rows), static=sum(r["static"] for r in rows),
               status=dict(Counter(r["status"] for r in rows)))
    if not start:
        out["both"] = sum(x and y for x, y in zip(good[::2], good[1::2]))
    if tag != "binder_d":
        out["screened"] = sum(ok and r["static"] and not r["origin"]["overlap"] and bool(forms(r["answer"]))
                              for ok, r in zip(good, rows))
        out["overlap"] = sum(r["origin"]["overlap"] for r in rows)
        preds = [tuple(x["fields"]) for x in outputs[start:start+len(labels)]]
        out["all_fields"] = sum(p == t for p, t in zip(preds, labels))
        out["by_axis"] = [sum(p[i] == t[i] for p, t in zip(preds, labels)) for i in range(5)]
    return out


def judge(texts, audit=False):
    check(audit or not REPORT.exists(), "use audit for completed run")
    stamp, info, answers = verify(texts, audit)
    origin = screen(texts)
    results, logs, test_hash = run_judge(stamp, texts, answers, origin, audit)
    groups = {}
    for group, start, labels in (("other_author", 0, EXTERNAL), ("recombined", N, PRODUCTS)):
        groups[group] = {t: summarize(results, t, out, start, labels) for t, out in answers.items()
                         if len(out) >= start+len(labels)}
        print(group, {t: s["passed"] for t, s in groups[group].items()}, flush=True)
    report = dict(protocol="Development only. Same product semantics across groups; no pooling. "
                  "Generated from elementary programs. Shared Dijkstra backbone. Binder D external control only.",
                  manifest=info, seal=stamp, submissions=stamped(answers), judgments=logs, vectors=test_hash,
                  attempts=1, distinct_jobs=len(results), pyodide="0.27.7", complexity_checked=False, groups=groups)
    check(verify(texts, False)[0] == stamp, "changed seal")
    if audit:
        check(load(REPORT) == report, "changed report")
        print("audit OK", digest(REPORT))
    else:
        save(REPORT, report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("all", "seal", "judge", "audit"))
    step = parser.parse_args().step
    conf()
    texts = questions()
    if step in ("all", "seal"):
        seal(texts)
    if step != "seal":
        judge(texts, step == "audit")


if __name__ == "__main__":
    main()

