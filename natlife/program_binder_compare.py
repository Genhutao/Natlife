"""Verify like-for-like comparisons across separately sealed development runs.

Variants of the same operation family are correlated. Report both paired
wins/losses at the original question granularity and the number of families for
which all sampled variants and both surface forms passed. Never pool answers.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import torch

from .continual import digest
from .induction_audit import family
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_run import (
    TrainingScreen, check, judge_rows, load, measure, once, partition, verify,
)


def paired(old, new, subsets):
    results = {}
    for group, indices in subsets.items():
        bins = Counter((old[i], new[i]) for i in indices)
        results[group] = dict(
            questions=len(indices),
            retained=bins[True, True], gained=bins[False, True],
            lost=bins[True, False], neither=bins[False, False],
        )
    return results


def grouped(cases):
    sections = defaultdict(list)
    for i, case in enumerate(cases):
        sections[case.group].append(i)
    sections["historical_pilot"] = [*sections["excluded_families"], *sections["pilot_reworded"]]
    sections["all_excluded_families"] = [*sections["excluded_families"], *sections["excluded_extra"]]
    return sections


def clusters(cases):
    shapes, relations, pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, case in enumerate(cases):
        if case.plan is None:
            continue
        p = case.plan
        shapes[family(case.reference)].append(i)
        relations[p.view, p.measure, p.where, p.reduce].append(i)
        pairs[case.pair].append(i)
    check(None not in shapes, "unparseable reference")
    check(len(pairs) == 179 and all(len(g) == 2 for g in pairs.values()), "paired count")
    return dict(raw_ast_family=shapes, predicate_and_reduction=relations, prompt_pairs=pairs)


def successes(groups, flags):
    return {g: [all(flags[i] for i in ids) for ids in parts.values()] for g, parts in groups.items()}


def compare(labels, destination, audit=False):
    train, info, raw = teaching()
    cases = partition(train, raw)
    screen = TrainingScreen(train)
    manifests = {}
    records = {}
    vectors = set()
    for label in labels:
        report_file = path(label, ".json", RESULTS)
        published = load(report_file)
        tags = list(published["models"])
        seal, frozen = verify(label, cases, info, tags)
        check(seal == published["seal"], "published seal drift")
        detail, receipts, suite_hash = judge_rows(label, frozen, cases, screen, seal, audit=True)
        check(receipts == published["judgments"] and suite_hash == published["vectors"], "judge drift")
        vectors.add(suite_hash)
        manifests[label] = dict(seal=seal, report=digest(report_file))
        for tag in tags:
            check(tag not in records, "ambiguous branch")
            rows = [
                dict(detail[i, r["answer"]], diag=r["diag"]) for i, r in enumerate(frozen["answers"][tag])
            ]
            check(measure(cases, rows, screen) == published["models"][tag], "score mismatch")
            records[tag] = rows
    check(len(vectors) == 1, "different test vectors")
    subsets = grouped(cases)
    cl = clusters(cases)
    flags, all_pass = {}, {}
    report = dict(
        note="Same prompts, split, and identical WASM vectors. Rows are correlated. "
        "A cluster only counts if all its variants passed in both wordings. No pooling.",
        manifests=manifests, code=digest(ROOT / "program_binder_compare.py"),
        comparisons={}, cluster_totals={}, failures={},
    )
    for tag, rows in records.items():
        flags[tag] = [r["status"] == "small_cases_passed" for r in rows]
        all_pass[tag] = successes(cl, flags[tag])
        report["cluster_totals"][tag] = {
            key: dict(groups=len(hits), all_passed=sum(hits)) for key, hits in all_pass[tag].items()
        }
        by_view = defaultdict(Counter)
        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            if case.group != "order_original":
                continue
            by_view[case.plan.view].update(
                questions=1, passed=int(flags[tag][i]),
                runtime=int(row["status"] == "runtime"),
                wrong=int(row["status"] == "wrong"),
            )
        report["failures"][tag] = {k: dict(v) for k, v in by_view.items()}
    for j, right in enumerate(records):
        for left in list(records)[:j]:
            item = paired(flags[left], flags[right], subsets)
            for group in cl:
                a = all_pass[left][group]
                b = all_pass[right][group]
                item.update(paired(a, b, {group: list(range(len(a)))}))
            report["comparisons"][f"{left}_to_{right}"] = item
    result = path(destination, ".json", RESULTS)
    if audit:
        check(load(result) == report, "comparison drift")
    else:
        once(result, report)
    print("clusters", report["cluster_totals"], "report", digest(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination")
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    compare(**vars(parser.parse_args()))

