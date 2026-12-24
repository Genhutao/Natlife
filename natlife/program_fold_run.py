"""Single-attempt stream-to-graph transfer. No host execution of generated code."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from . import program_general_run as protocol
from .continual import digest
from .program_fold import Composer
from .program_fold_course import language, streams
from .program_fold_eval import bank, questions
from .program_fold_fit import FIT, MODEL, PARENT, PRIOR, base, sources
from .program_general_fit import save_new, setup
from .program_general_worker import browser, rss_mib, worker
from .program_semantic_fit import RESULTS, ROOT, STORE, check, stamped
from .program_shift_course import records
from .program_shift_run import screen as prior_screen

BRANCHES = ("full", "pooled", "additive")
NAMES = ("graph", "maximize", "coupon", "exact", "history", "score")
METRICS = ("sum", "absolute", "squared", "peak")
SEAL = STORE / "program_fold_seal.json"
RECEIPT = STORE / "program_fold_receipt.json"
REPORT = RESULTS / "program_fold_execution.json"


def collection():
    rows = list(questions())
    target, texts = zip(*rows, strict=True)
    check(
        len(rows) == 64 and len(set(target)) == len(rows) and len(set(texts)) == len(rows),
        "invalid design",
    )
    check(not any(f[:-1] in dict(records()) for f in target), "taught graph")
    return target, texts


def manifest(engine, texts):
    earlier = protocol.manifest(texts, engine)
    fit = protocol.load(FIT)
    check(
        fit["weights"] == digest(MODEL)
        and fit["sources"] == sources()
        and fit["parent"] == digest(PRIOR)
        and fit["parent_fit"] == digest(PARENT),
        "changed fit",
    )
    return dict(
        execution=digest(Path(__file__)),
        transfer=digest(ROOT / "program_fold_eval.py"),
        check_training=digest(ROOT / "program_shift_run.py"),
        reference=digest(ROOT / "program_shift_eval.py"),
        judge=earlier["source"],
        pyodide=earlier["pyodide"],
        weights=fit["weights"],
        training=digest(FIT),
        texts=stamped(texts),
        branches=list(BRANCHES),
    )


def submissions(texts):
    learned = torch.load(MODEL, weights_only=True, map_location="cpu")
    model = Composer(learned, base())
    outputs = {}
    for branch in BRANCHES:
        rows = []
        for q in texts:
            program, fields, witnesses, site = model.generate(q, branch)
            rows.append(
                dict(
                    question=protocol.fingerprint(q),
                    answer=program,
                    fields=fields,
                    focus=witnesses if branch != "pooled" else [*([None] * 5), witnesses[-1]],
                    site=site,
                )
            )
        outputs[branch] = rows
    return outputs


def seal(engine, texts):
    check(not (SEAL.exists() or RECEIPT.exists() or REPORT.exists()), "new experiment only")
    info = manifest(engine, texts)
    outputs = submissions(texts)
    check(info == manifest(engine, texts), "generation drift")
    stamp = save_new(SEAL, dict(manifest=info, outputs=outputs))
    save_new(RECEIPT, dict(manifest=stamped(info), seal=stamp))
    print("sealed", stamp, flush=True)


def verify(engine, texts):
    stamp = digest(SEAL)
    info = manifest(engine, texts)
    data = protocol.load(SEAL)
    check(
        data["manifest"] == info
        and protocol.load(RECEIPT) == dict(manifest=stamped(info), seal=stamp),
        "seal drift",
    )
    check(data["outputs"] == submissions(texts), "prediction drift")
    return stamp, info, data["outputs"]


class Coverage:
    def __init__(self, texts):
        self.prior = prior_screen(texts)
        fit = protocol.load(FIT)
        codes = list(streams())
        local = list(language())
        check(stamped(codes) == fit["streams"] and stamped(local) == fit["text"], "stream drift")
        rows = [("", s, "stream") for _, _, s in codes]
        rows.extend((q, codes[0][2], "clause") for q, _ in local)
        self.local = protocol.TrainingScreen(rows)
        check(not any(self.check(q, q, "")["overlap"] for q in texts), "prompt overlap")

    def check(self, q, prompt, code):
        a = self.prior.check(q, prompt, code)
        b = self.local.check(q, prompt, code)
        return dict(original=a, stream=b, overlap=a["overlap"] or b["overlap"])


def run_chunk(path, stamp, suite, jobs, tests, texts, origin, engine):
    rows = []
    sample = rss_mib()
    with browser(engine) as page:
        for i, source in jobs:
            check(rss_mib() < 1900, "memory")
            data = engine.check(page, source, tests[i])
            rows.append(
                dict(
                    **data,
                    index=i,
                    question_sha256=protocol.fingerprint(texts[i]),
                    answer=source,
                    static=protocol.clean(source),
                    origin=origin.check(texts[i], texts[i], source),
                )
            )
            sample = max(sample, rss_mib())
            check(sample < 2000, "memory")
    save_new(path, dict(seal=stamp, suite=suite, rows=rows, sampled_mib=sample))


def execute(engine, stamp, labels, texts, outputs, audit):
    origin = Coverage(texts)
    tests_by_label = bank()
    check(set(tests_by_label) == set(labels), "vector coverage")
    tests = [tests_by_label[f] for f in labels]
    suite = stamped(tests)
    keys = list(
        dict.fromkeys(
            (i, item["answer"]) for branch in BRANCHES for i, item in enumerate(outputs[branch])
        )
    )
    judged, logs = {}, {}
    peak = 0
    for start in range(0, len(keys), 12):
        path = STORE / f"program_fold_batch_{start:03}.json"
        part = keys[start : start + 12]
        if not audit and not path.exists():
            run_chunk(path, stamp, suite, part, tests, texts, origin, engine)
        saved = protocol.load(path)
        check(saved["seal"] == stamp and saved["suite"] == suite, "unrelated receipt")
        peak = max(peak, saved["sampled_mib"])
        logs[path.name] = digest(path)
        for job, row in zip(part, saved["rows"], strict=True):
            protocol.validate(row, job, texts, tests, origin)
            judged[job] = row
        if not audit:
            print("verified", len(judged), "/", len(keys), "sample MiB", peak, flush=True)
    return judged, logs, suite, peak


def summarize(labels, outputs, judged):
    result = {}
    for branch, items in outputs.items():
        verdicts = [judged[i, v["answer"]] for i, v in enumerate(items)]
        solved = [protocol.passing(v) for v in verdicts]
        predicted = [tuple(v["fields"]) for v in items]

        def report(ids):
            return dict(
                items=len(ids),
                passed=sum(solved[i] for i in ids),
                matched=sum(verdicts[i]["passed"] for i in ids),
                cases=sum(verdicts[i]["total"] for i in ids),
                overlap=sum(bool(verdicts[i]["origin"]["overlap"]) for i in ids),
                exact_read=sum(predicted[i] == labels[i] for i in ids),
                status=dict(Counter(verdicts[i]["status"] for i in ids)),
                by_field={
                    name: sum(predicted[i][j] == labels[i][j] for i in ids)
                    for j, name in enumerate(NAMES)
                },
            )

        def chosen(test):
            return [i for i, t in enumerate(labels) if test(t)]

        by_score = {key: report(chosen(lambda row: row[-1] == j)) for j, key in enumerate(METRICS)}
        by_graph = {
            key: report(chosen(lambda row: row[0] == j and row[-1] != 0))
            for j, key in enumerate(("dag", "bounded"), 1)
        }
        same = [solved[i : i + 4] for i in range(0, len(labels), 4)]
        reports = dict(
            all=report(range(len(items))),
            by_score=by_score,
            novel_graph=by_graph,
            new_operations=report(chosen(lambda row: row[-1] != 0)),
            all_four=sum(all(q) for q in same),
            same_constraints=len(same),
            failures=[
                dict(
                    item=i + 1, prediction=p, expected=t, passed=v["passed"], site=items[i]["site"]
                )
                for i, (p, t, v) in enumerate(zip(predicted, labels, verdicts, strict=True))
                if not solved[i]
            ],
        )
        result[branch] = reports
        print(
            branch,
            reports["all"]["passed"],
            reports["new_operations"]["passed"],
            reports["all"]["by_field"],
            flush=True,
        )
    return result


def main(step):
    setup()
    engine = worker()
    labels, texts = collection()
    if step in ("all", "seal"):
        seal(engine, texts)
    if step == "seal":
        return
    audit = step == "audit"
    check(audit or not REPORT.exists(), "previous report")
    stamp, info, outputs = verify(engine, texts)
    rows, logs, suite, peak = execute(engine, stamp, labels, texts, outputs, audit)
    result = summarize(labels, outputs, rows)
    check(manifest(engine, texts) == info and digest(SEAL) == stamp, "changed after execution")
    report = dict(
        scope="Development transfer. Same-author prompts, shared base graph programs. No non-additive graph demonstration. Not an independent hard-programming score.",
        manifest=info,
        attempts=1,
        complexity_checked=False,
        labels=stamped(labels),
        seal=stamp,
        vectors=suite,
        judgments=logs,
        submissions=stamped(outputs),
        sampled_mib=peak,
        distinct_jobs=len(rows),
        results=result,
    )
    if audit:
        check(report == protocol.load(REPORT), "report drift")
    else:
        save_new(REPORT, report)
    print("verified", digest(REPORT), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("seal", "all", "judge", "audit"))
    main(cli.parse_args().step)
