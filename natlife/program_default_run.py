"""Seal per-question predictions across both tasks before creating either test bank."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from . import program_general_run as protocol
from .continual import digest
from .program_default import OptionalOperation
from .program_default_course import course
from .program_default_fit import FIT, MODEL, PARENT, PARENT_FIT, parent, sources
from .program_fold_course import streams
from .program_fold_run import NAMES, Coverage, bank, collection, run_chunk
from .program_fold_run import manifest as earlier
from .program_general_fit import save_new, setup
from .program_general_worker import worker
from .program_semantic_fit import RESULTS, ROOT, STORE, check, stamped
from .program_shift_run import group_data, vector_bank

BRANCHES = ("full", "base", "prior", "keep", "local")
SEAL = STORE / "program_default_seal.json"
RECEIPT = STORE / "program_default_receipt.json"
REPORT = RESULTS / "program_default_execution.json"


def items():
    old, original, _ = group_data()
    new, added = collection()
    labels = [(*v, 0) for v in old] + list(new)
    texts = list(original) + list(added)
    check(
        len(labels) == len(texts) == len(set(texts)) and len(old) == 136 and len(added) == 64,
        "changed suites",
    )
    return texts, labels, len(old)


def manifest(engine, texts):
    fit = protocol.load(FIT)
    check(
        fit["sources"] == sources()
        and fit["weights"] == digest(MODEL)
        and fit["parent"] == digest(PARENT)
        and fit["parent_fit"] == digest(PARENT_FIT),
        "training drift",
    )
    return dict(
        prior=earlier(engine, texts),
        fit=digest(FIT),
        weights=digest(MODEL),
        source={
            f: digest(ROOT / f)
            for f in [
                Path(__file__).name,
                "program_fold_run.py",
                "program_shift_run.py",
                "program_shift_eval.py",
                "program_fold_eval.py",
                "program_general_worker.py",
            ]
        },
        branches=list(BRANCHES),
        texts=stamped(texts),
    )


def generate(texts):
    rt = OptionalOperation(torch.load(MODEL, map_location="cpu", weights_only=True), parent())
    outputs = {}
    for k in BRANCHES:
        rows = []
        for s in texts:
            code, v, pos, site = rt.generate(s, k)
            rows.append(
                dict(question=protocol.fingerprint(s), fields=v, focus=pos, site=site, answer=code)
            )
        outputs[k] = rows
    return outputs


class Screen:
    def __init__(self, texts):
        self.old = Coverage(texts)
        data = list(course())
        check(stamped(data) == protocol.load(FIT)["text"], "corpus drift")
        code = next(streams())[2]
        self.extra = protocol.TrainingScreen([(q, code, "local") for q, _ in data])
        check(not any(self.check(q, q, "")["overlap"] for q in texts), "overlap")

    def check(self, q, prompt, code):
        a = self.old.check(q, prompt, code)
        b = self.extra.check(q, prompt, code)
        return dict(original=a, current=b, overlap=a["overlap"] or b["overlap"])


def execute(engine, stamp, texts, labels, bound, outs, audit):
    old = vector_bank()
    new = bank()
    tests = [old[v[:-1]] if i < bound else new[v] for i, v in enumerate(labels)]
    check(all(tests), "empty cases")
    suite = stamped(tests)
    origin = Screen(texts)
    jobs = list(dict.fromkeys((i, res["answer"]) for k in BRANCHES for i, res in enumerate(outs[k])))
    judged = {}
    logs = {}
    peak = 0
    for i in range(0, len(jobs), 12):
        path = STORE / f"program_default_batch_{i:03}.json"
        part = jobs[i : i + 12]
        if not audit and not path.exists():
            run_chunk(path, stamp, suite, part, tests, texts, origin, engine)
        result = protocol.load(path)
        check(result["suite"] == suite and result["seal"] == stamp, "wrong batch")
        peak = max(peak, result["sampled_mib"])
        logs[path.name] = digest(path)
        for key, row in zip(part, result["rows"], strict=True):
            protocol.validate(row, key, texts, tests, origin)
            judged[key] = row
        if not audit:
            print("verified", len(judged), "/", len(jobs), "MiB", peak, flush=True)
    return judged, logs, suite, peak


def summarize(outs, labels, bound, judged):
    n = len(labels)
    groups = {
        "implicit": list(range(bound)),
        "explicit": list(range(bound, n)),
        "ordinary": [i for i in range(bound, n) if not labels[i][-1]],
        "nonadditive": [i for i in range(bound, n) if labels[i][-1]],
    }
    result = {}
    for k, rows in outs.items():
        reports = {}
        for g, ids in groups.items():
            scores = [judged[i, rows[i]["answer"]] for i in ids]
            predictions = [tuple(rows[i]["fields"]) for i in ids]
            same = [q == labels[i] for q, i in zip(predictions, ids, strict=True)]
            errors = [
                dict(
                    item=i + 1,
                    expected=labels[i],
                    predicted=rows[i]["fields"],
                    focus=rows[i]["focus"],
                    matched=v["passed"],
                    status=v["status"],
                )
                for i, v in zip(ids, scores, strict=True)
                if not protocol.passing(v)
            ]
            reports[g] = dict(
                count=len(ids),
                passed=len(ids) - len(errors),
                read=sum(same),
                selected=sum(rows[i]["focus"] is not None for i in ids),
                changed=sum(rows[i]["site"] >= 0 for i in ids),
                by_field={
                    f: sum(rows[i]["fields"][j] == labels[i][j] for i in ids)
                    for j, f in enumerate(NAMES)
                },
                matched=sum(v["passed"] for v in scores),
                cases=sum(v["total"] for v in scores),
                status=dict(Counter(v["status"] for v in scores)),
                overlap=sum(bool(v["origin"]["overlap"]) for v in scores),
                failures=errors,
            )
        result[k] = reports
        print(k, [(g, v["passed"], v["selected"]) for g, v in reports.items()], flush=True)
    return result


def main(step):
    setup()
    engine = worker()
    texts, labels, bound = items()
    info = manifest(engine, texts)
    if step in ("seal", "all"):
        check(not (SEAL.exists() or REPORT.exists() or RECEIPT.exists()), "already sealed")
        predictions = generate(texts)
        check(manifest(engine, texts) == info, "source drift")
        stamp = save_new(SEAL, dict(manifest=info, outputs=predictions))
        save_new(RECEIPT, dict(manifest=stamped(info), seal=stamp))
        print("sealed", stamp, flush=True)
        if step == "seal":
            return
    audit = step == "audit"
    check(audit or not REPORT.exists(), "existing report")
    stamp = digest(SEAL)
    data = protocol.load(SEAL)
    check(
        data["manifest"] == info and protocol.load(RECEIPT) == dict(manifest=stamped(info), seal=stamp),
        "receipt drift",
    )
    outs = data["outputs"]
    check(outs == generate(texts), "generation drift")
    rows, logs, suite, peak = execute(engine, stamp, texts, labels, bound, outs, audit)
    result = summarize(outs, labels, bound, rows)
    check(info == manifest(engine, texts) and stamp == digest(SEAL), "drift after execution")
    report = dict(
        scope="Existing graph development suites. Reused constraints, no independent difficulty or complexity credit.",
        attempts=1,
        manifest=info,
        complexity_checked=False,
        seal=stamp,
        labels=stamped(labels),
        submissions=stamped(outs),
        judgments=logs,
        vectors=suite,
        distinct_jobs=len(rows),
        sampled_mib=peak,
        results=result,
    )
    if audit:
        check(report == protocol.load(REPORT), "report drift")
    else:
        save_new(REPORT, report)
    print("verified", digest(REPORT), flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("step", choices=("seal", "judge", "all", "audit"))
    main(cmd.parse_args().step)
