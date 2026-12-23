"""Matched wording controls and an independently phrased, disjoint story set.

The ordinary form for each warehouse task is retested with the warehouse
vectors. Twenty-four further plans are chosen without replacement or prediction
access. They receive an original and a new tournament wording with paired tests.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from random import Random

import torch

from .continual import digest
from .induction_audit import family
from .order_concepts import canonical
from .order_program import AFFINE, FOLDS
from .program_binder import sentence
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_run import (
    TrainingScreen, check, forms, judge_rows, load, normalized, once, partition,
    seal, tests_after_seal, verify,
)
from .program_binder_shift import shift_cases
from .program_provenance import fingerprint

SEED = 935477


def expression(key):
    if key == "absolute":
        return "abs(points[i]-points[j])"
    left, right = AFFINE[key]
    x = ("" if abs(left) == 1 else f"{abs(left)}*") + "points[i]"
    y = ("" if abs(right) == 1 else f"{abs(right)}*") + "points[j]"
    if left < 0:
        return y + "-" + x
    return x + ("+" if right > 0 else "-") + y


def tournament(p):
    rule = {
        "above": "v > k", "below": "v < k", "ge": "v >= k", "le": "v <= k",
        "equal": "v == k", "between": "l <= v <= r", "inside": "l < v < r",
        "left_closed": "l <= v < r", "right_closed": "l < v <= r",
        "positive": "v > 0", "negative": "v < 0",
        "nonnegative": "v >= 0", "nonpositive": "v <= 0",
    }[p.where]
    parameters = {1: "只传入 points", 2: "依次传入 points 和整数 k", 3: "依次传入 points 和两个整数 l、r，且 l <= r"}[p.arity]
    goal = {
        "number": "求符合条件的场次对总数，找不到时为 0。",
        "gap_total": "把所有符合条件的场次对的间隔 j-i 相加，没有时为 0。",
        "longest": f"求符合条件的场次对中最大的间隔 j-i，找不到时为 {p.empty}。",
        "shortest": f"求符合条件的场次对中最小的间隔 j-i，找不到时为 {p.empty}。",
    }[p.reduce]
    modulus = f"答案对 {p.mod} 取余。" if p.mod else ""
    return (
        f"比赛已结束，得分按场次依次存成整数数组 points，分数可正可负也可为零。{parameters}。"
        f"考虑所有下标对 i<j，位置不同要分开算。令 v={expression(p.measure)}，只看 {rule} 的情形。"
        f"{goal}{modulus}请让函数直接返回结果，兼顾空表和大规模输入。"
    )


def matched(standard, screen):
    old = {c.plan: c for c in standard if c.group == "order_original"}
    warehouse = shift_cases(standard, screen)
    used = {family(c.reference) for c in warehouse}
    controls = [replace(old[c.plan], pair=c.pair, group="warehouse_control") for c in warehouse]
    pool = [c for c in old.values() if c.plan.view == "pair" and c.plan.reduce in FOLDS]
    Random(SEED).shuffle(pool)
    sample = []
    for c in pool:
        key = family(c.reference)
        if key in used or not forms(c.reference).isdisjoint(screen.forms):
            continue
        used.add(key)
        sample.append(replace(c, group="tournament_control", pair=len(sample) + 200))
        if len(sample) == 24:
            break
    check(len(sample) == 24, "insufficient fresh families")
    stories = [replace(c, question=tournament(c.plan), group="tournament") for c in sample]
    check(all(canonical(c.question) not in screen.normalized_questions for c in stories), "text leakage")
    check(len({c.question for c in stories}) == 24, "duplicate narrative")
    return controls + sample + stories, warehouse


def exposure(tag, groups):
    report = load(path(tag + "_training", ".json", RESULTS))
    if "auxiliary" not in report:
        return None
    fp = path(tag + "_exposure", ".json")
    check(digest(fp) == report["auxiliary"]["exposure"], "auxiliary fingerprint drift")
    hashes = {kind: set(items) for kind, items in load(fp).items()}
    scores = {}
    for kind, cases in groups.items():
        score = Counter()
        for c in cases:
            for key, text in (
                ("raw", c.question), ("canonical", canonical(c.question)), ("encoded_text", sentence(c.question)),
            ):
                score[key] += int(fingerprint(text) in hashes[key])
        scores[kind] = dict(score)
        check(not score["raw"], "seen auxiliary training question")
    return scores


def check_warehouse(label, tag, info, cases):
    receipt = load(path(label + "_receipt", ".json"))
    stamp, frozen = verify(label, cases, info, receipt["tags"])
    check(tag in frozen["answers"], "warehouse branch missing")
    report = load(path(label, ".json", RESULTS))
    check(report["seal"] == stamp and report["program_code"] == digest(ROOT / "program_binder_shift.py"),
          "warehouse report mismatch")
    from .program_actions_run import hashed

    check(report["vectors"] == hashed(tests_after_seal(cases)), "warehouse vectors changed")
    rows = {}
    for name, h in report["judgments"].items():
        fp = ROOT / "adapters" / name
        check(fp.parent == ROOT / "adapters" and fp.name.startswith("program_binder_") and digest(fp) == h,
              "warehouse receipt changed")
        part = load(fp)
        check(part["seal"] == stamp and part["vectors"] == report["vectors"], "stale warehouse receipt")
        for result in part["rows"]:
            rows[result["index"], result["answer"]] = result
    return [rows[i, r["answer"]] for i, r in enumerate(frozen["answers"][tag])], digest(path(label, ".json", RESULTS))


def pair_metric(before, after):
    check(len(before) == len(after) == 24, "changed matched denominator")
    stats = Counter()
    for a, b in zip(before, after, strict=True):
        hit = a["status"] == "small_cases_passed"
        other = b["status"] == "small_cases_passed"
        stats.update(
            n=1, original=int(hit), narrative=int(other),
            both=int(hit and other), lost=int(hit and not other), gained=int(not hit and other),
            neither=int(not hit and not other),
            narrative_unmatched=int(other and b["static"] and not b["origin"]["overlap"] and bool(forms(b["answer"]))),
            same_code=int(bool(normalized(a["answer"])) and normalized(a["answer"]) == normalized(b["answer"])),
            original_cases=a["passed"], narrative_cases=b["passed"], total=b["total"],
        )
    return dict(stats)


def run(step, label, mappings):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tags = [name for name, _ in mappings]
    check(len(set(tags)) == len(tags), "duplicate model")
    train, info, raw = teaching()
    standard = partition(train, raw)
    screen = TrainingScreen(train)
    cases, warehouse = matched(standard, screen)
    file = path(label + "_design", ".json")
    design = dict(
        code={k: digest(ROOT / k) for k in ("program_binder_shift.py", "program_binder_transfer.py")},
        seed=SEED, source_labels=dict(mappings),
    )
    if step in ("all", "seal"):
        seal(label, cases, info, tags)
        once(file, dict(design, seal=digest(path(label + "_seal", ".json"))))
    if step == "seal":
        return
    audit = step == "audit"
    stamp, frozen = verify(label, cases, info, tags, regenerate=audit)
    check(load(file) == dict(design, seal=stamp), "matched protocol drift")
    groups = dict(standard=standard, warehouse=warehouse, tournament=cases[48:])
    seen = {tag: exposure(tag, groups) for tag in tags}
    left, right = tests_after_seal(cases), tests_after_seal(warehouse)
    check([x[2] for x in left[:24]] == [x[2] for x in right], "warehouse vectors differ")
    check([x[2] for x in left[24:48]] == [x[2] for x in left[48:]], "tournament vectors differ")
    details, logs, vectors = judge_rows(label, frozen, cases, screen, stamp, audit)
    result = dict(
        note="Same reference operations and WASM inputs within each pair. Tournament plans have no "
             "literal-erased reference family shared with the warehouse set or current training. "
             "All tasks remain public synthetic development tasks, not challenge questions.",
        seal=stamp, design=design, vectors=vectors, judgments=logs, additional_training_overlap=seen,
        attempts=1, pyodide="0.27.7", complexity_checked=False, models={},
    )
    for tag, previous in mappings:
        rows = [details[i, item["answer"]] for i, item in enumerate(frozen["answers"][tag])]
        stories, old = check_warehouse(previous, tag, info, warehouse)
        result["models"][tag] = dict(
            warehouse=pair_metric(rows[:24], stories), tournament=pair_metric(rows[24:48], rows[48:]),
            earlier_report=old,
        )
        print(tag, result["models"][tag], flush=True)
    target = path(label, ".json", RESULTS)
    if audit:
        check(load(target) == result, "comparison changed")
    else:
        once(target, result)
    print("matched", digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "audit", "all"))
    parser.add_argument("label")
    parser.add_argument("mappings", nargs="+")
    args = parser.parse_args()
    run(args.step, args.label, [entry.split("=") for entry in args.mappings])

