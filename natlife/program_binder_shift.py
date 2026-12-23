"""Independent wording pressure test on held ordered operation combinations.

Every pair differs in one semantic field. Selection uses the training split
and operation labels only. Inputs and expected outputs are built after sealing.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random

import torch

from .continual import digest
from .induction_audit import family
from .order_concepts import canonical
from .order_program import AFFINE, FOLDS
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_run import (
    TrainingScreen, check, forms, judge_rows, load, normalized, once, partition, seal,
    tests_after_seal, verify,
)

SEED = 647213
FACTORS = ("measure", "where", "reduce")
PER_FACTOR = 4


def equation(key):
    if key == "absolute":
        return "两批净入库量之差的绝对值"
    first, second = AFFINE[key]

    def term(value, label):
        scale = "" if abs(value) == 1 else str(abs(value)) + " * "
        return scale + "stock[" + label + "]"

    left = term(first, "i")
    right = term(second, "j")
    if first < 0:
        return right + " - " + left
    return left + (" + " if second > 0 else " - ") + right


def wording(p):
    signature = {1: "stock", 2: "stock, mark", 3: "stock, low, high"}[p.arity]
    test = {
        "above": "比 mark 大",
        "below": "小于 mark",
        "ge": "不低于 mark",
        "le": "不超过 mark",
        "equal": "刚好等于 mark",
        "between": "落在 low 和 high 之间，两个端点都算",
        "inside": "落在 low 和 high 之间，两个端点都不算",
        "left_closed": "达到 low，但还不到 high",
        "right_closed": "大于 low 而且不大于 high",
        "positive": "严格为正",
        "negative": "严格为负",
        "nonnegative": "不小于零",
        "nonpositive": "不大于零",
    }[p.where]
    result = {
        "number": "请返回最终有多少对批次合格。",
        "gap_total": "一对合格批次贡献 j-i，请把全部贡献相加后返回。",
        "shortest": f"合格批次对中，最小的 j-i 是多少？没有合格的就返回 {p.empty}。",
        "longest": f"合格批次对中，最大的 j-i 是多少？没有合格的就返回 {p.empty}。",
    }[p.reduce]
    modulo = f"返回前先对 {p.mod} 取模。" if p.mod else ""
    return (
        f"仓库按登记顺序记录每批的净入库量，整数表 stock 允许负数，也可能为空。请实现 solve({signature})。"
        "任选先后两批 i 和 j，要求 i < j，中间可以隔着其他批次。批号不同就分别考虑，哪怕净入库量碰巧一样。"
        f"每对的核算值为 {equation(p.measure)}。核算值{test}时，这对批次才合格。"
        f"{result}{modulo}批次数可能达到二十万，不能逐对枚举。"
    )


def choose(cases, exposure):
    pool = [
        c for c in cases if c.group == "order_original" and c.plan.view == "pair"
        and c.plan.reduce in FOLDS and forms(c.reference).isdisjoint(exposure)
    ]
    candidates = {key: [] for key in FACTORS}
    shapes = [family(c.reference) for c in pool]
    for i, j in combinations(range(len(pool)), 2):
        left, right = pool[i].plan, pool[j].plan
        if left.arity != right.arity or shapes[i] == shapes[j]:
            continue
        changed = [k for k in FACTORS if getattr(left, k) != getattr(right, k)]
        if len(changed) == 1 and left.mod == right.mod and left.empty == right.empty:
            candidates[changed[0]].append((i, j))
    print("eligible pairs", {k: len(v) for k, v in candidates.items()}, flush=True)
    # Prioritize rare axes and retry deterministic matchings without inspecting
    # any generated answers, vectors or previously measured model outputs.
    rng = Random(SEED)
    for _ in range(400):
        selected, used = [], set()
        for axis in sorted(FACTORS, key=lambda key: len(candidates[key])):
            options = candidates[axis][:]
            rng.shuffle(options)
            count = 0
            for i, j in options:
                if used.intersection((shapes[i], shapes[j])):
                    continue
                selected.append((axis, pool[i], pool[j]))
                used.update((shapes[i], shapes[j]))
                count += 1
                if count == PER_FACTOR:
                    break
        if len(selected) == len(FACTORS) * PER_FACTOR:
            return selected
    raise ValueError("insufficient nonoverlapping pairs")


def shift_cases(standard, screen):
    chosen = choose(standard, screen.forms)
    cases = []
    for i, (axis, left, right) in enumerate(chosen):
        for case in (left, right):
            q = wording(case.plan)
            check(canonical(q) not in screen.normalized_questions, "question overlap")
            cases.append(replace(case, question=q, group=axis, pair=i))
    check(len({c.question for c in cases}) == len(cases), "duplicate question")
    check(len({family(c.reference) for c in cases}) == len(cases), "same family within pressure group")
    return cases


def assess(cases, rows, distinct):
    groups = {key: Counter() for key in (*FACTORS, "all")}
    for i in range(0, len(rows), 2):
        pair = rows[i : i + 2]
        valid = [r["status"] == "small_cases_passed" for r in pair]
        candidates = [
            hit and row["static"] and row["diag"]["ended"] and not row["origin"]["overlap"]
            and bool(forms(row["answer"]))
            for hit, row in zip(valid, pair, strict=True)
        ]
        codes = [normalized(r["answer"]) for r in pair]
        for group in (cases[i].group, "all"):
            groups[group].update(
                pairs=1, questions=2, distinguishable=int(distinct[i // 2]),
                passed=sum(valid), screened=sum(candidates),
                both=int(all(valid)), screened_both=int(all(candidates)),
                identical_program=int(bool(codes[0]) and codes[0] == codes[1]),
                cases=sum(r["total"] for r in pair), passed_cases=sum(r["passed"] for r in pair),
                runtime=sum(r["status"] == "runtime" for r in pair),
                timeout=sum(r["status"] == "timeout" for r in pair),
            )
    return {k: dict(s) for k, s in groups.items()}


def run(step, label, tags):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, raw = teaching()
    standard = partition(train, raw)
    screen = TrainingScreen(train)
    cases = shift_cases(standard, screen)
    code = digest(ROOT / "program_binder_shift.py")
    extra = path(label + "_design", ".json")
    if step in ("seal", "all"):
        seal(label, cases, info, tags)
        once(extra, dict(code=code, seed=SEED, seal=digest(path(label + "_seal", ".json"))))
    if step not in ("judge", "audit", "all"):
        return
    audit = step == "audit"
    stamp, frozen = verify(label, cases, info, tags, regenerate=audit)
    check(load(extra) == dict(code=code, seed=SEED, seal=stamp), "design drift")
    suite = tests_after_seal(cases)
    distinguishable = []
    for i in range(0, len(cases), 2):
        a, b = suite[i][2], suite[i + 1][2]
        check([args for args, _ in a] == [args for args, _ in b], "unpaired inputs")
        distinguishable.append(any(x != y for x, y in zip(a, b, strict=True)))
    details, files, vectors = judge_rows(label, frozen, cases, screen, stamp, audit)
    report = dict(
        scope="New warehouse narrative for a subset of public synthetic development tasks. "
        "Only one factor changes per pair. This is a wording and contrast check, not new algorithms. "
        "Selection used no model predictions. One independent submission per prompt, no pooling.",
        program_code=code, seed=SEED, manifest=frozen["manifest"], seal=stamp, judgments=files,
        vectors=vectors, pyodide="0.27.7", attempts=1, complexity_checked=False, models={},
    )
    for tag, outputs in frozen["answers"].items():
        rows = [dict(details[i, item["answer"]], diag=item["diag"]) for i, item in enumerate(outputs)]
        report["models"][tag] = assess(cases, rows, distinguishable)
        print(tag, report["models"][tag]["all"], flush=True)
    target = path(label, ".json", RESULTS)
    if audit:
        check(report == load(target), "pressure report drift")
    else:
        once(target, report)
    print("pressure", digest(target), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("inspect", "seal", "judge", "all", "audit"))
    parser.add_argument("label")
    parser.add_argument("tags", nargs="+")
    run(**vars(parser.parse_args()))

