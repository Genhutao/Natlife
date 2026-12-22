"""Exhaustive small-input reference semantics. Only imported by development checks."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from operator import ge, gt, le, lt
from random import Random


def keep(how, z, b=0, c=0):
    if how == "all":
        return True
    checks = {"above": gt, "gt": gt, "below": lt, "ge": ge, "le": le}
    if how in checks:
        return checks[how](z, b)
    order = {"positive": gt, "negative": lt, "nonnegative": ge, "nonpositive": le}
    if how in order:
        return order[how](z, 0)
    return {
        "between": b <= z <= c,
        "inside": b < z < c,
        "left_closed": b <= z < c,
        "right_closed": b < z <= c,
        "equal": z == b,
    }[how]


def chain(p, a):
    if p.view == "schedule":
        pool = sorted(a)
    else:
        pool = [(x, x, x) for x in a]
    outcomes = []
    for n in range(len(pool) + 1):
        for picks in combinations(pool, n):
            if all(keep(p.where, y[0] - x[1]) for x, y in zip(picks, picks[1:])):
                outcomes.append(
                    sum({"unit": 1, "width": v - u, "value": w}[p.measure] for u, v, w in picks)
                )
    best = max(outcomes)
    return best if p.reduce == "best" else outcomes.count(best)


def pair(key, x, y):
    return {
        "rise": y - x,
        "fall": x - y,
        "absolute": abs(x - y),
        "add": x + y,
        "forward2": y - 2 * x,
        "backward2": x - 2 * y,
        "double_l": 2 * x - y,
        "double_r": 2 * y - x,
        "forward3": y - 3 * x,
        "backward3": x - 3 * y,
    }[key]


def raw(p, a, *args):
    if p.view in ("schedule", "chain"):
        return chain(p, a)
    hits = []
    for i, j in combinations(range(len(a) + int(p.view == "span")), 2):
        if p.view == "span":
            part = a[i:j]
            z = {
                "sum": sum(part),
                "maximum": max(part),
                "minimum": min(part),
                "spread": max(part) - min(part),
            }[p.measure]
        else:
            z = pair(p.measure, a[i], a[j])
        if keep(p.where, z, *args):
            hits.append((z, j - i))
    values = [x for x, _ in hits]
    widths = [w for _, w in hits]
    if p.reduce in ("small", "large"):
        return sorted(values, reverse=p.reduce == "large")[args[0] - 1]
    return {
        "shortest": min(widths, default=p.empty),
        "longest": max(widths, default=p.empty),
        "gap_total": sum(widths),
        "number": len(hits),
        "total": sum(values),
        "weighted": sum(x * w for x, w in hits),
        "peak": max((x * w for x, w in hits), default=0),
    }[p.reduce]


def reference(p, *args):
    y = raw(p, *args)
    return y % p.mod if p.mod else y


def inputs(plan, rng, n=24):
    seeds = [[], [0], [-1, -1], [2, -3, 1], [0] * 5, [2, 2, 1, 1], [7, -6, 7, -6], [10**6, 1, -(10**6)]]
    for i in range(n):
        a = seeds[i] if i < len(seeds) else [rng.randint(-6, 6) for _ in range(rng.randint(0, 8))]
        if plan.view == "schedule":
            a = [[x, x + rng.randint(1, 4), rng.randint(-3, 3)] for x in a]
        if plan.reduce == "peak":
            a = list(map(abs, a))
        args = [a]
        if plan.reduce in ("small", "large"):
            while len(a) < 2:
                a = a + [rng.randint(-4, 4)]
            m = len(a) + int(plan.view == "span")
            mx = m * (m - 1) // 2
            args = [a, (1, mx, rng.randint(1, mx))[i % 3]]
        elif plan.arity == 3:
            b = rng.randint(-5, 4)
            args.extend([b, b + (0, 1, 9, rng.randint(0, 7))[i % 4]])
        elif plan.arity == 2:
            args.append(rng.randint(-5, 5))
        yield args, reference(plan, *args)


def validate(seed=522173):
    """Batch only fixed compiler checks with disjoint names, no shell execution of code."""
    import ast

    from playwright.sync_api import sync_playwright

    from . import wasm_judge
    from .order_course import language
    from .order_program import lower

    rng = Random(seed)
    stats = Counter()
    programs = []
    seen = set()
    for p in language():
        if p.mod or p.empty:
            if rng.random() > 0.07:
                continue
        text = lower(p)
        if text not in seen:
            seen.add(text)
            programs.append((p, text))
    with sync_playwright() as engine:
        browser = engine.chromium.launch()
        try:
            while programs:
                src = ""
                tests = []
                plans = []
                while programs and len(src) + len(programs[-1][1]) < 29800 and len(tests) < 960:
                    p, program = programs.pop()
                    k = len(plans)
                    tree = ast.parse(program)
                    tree.body[0].name = "case" + str(k)
                    src += ast.unparse(tree) + "\n"
                    tests.extend([([k, x], y) for x, y in inputs(p, rng)])
                    plans.append(p)
                keys = ", ".join("case" + str(k) for k in range(len(plans)))
                src += "def solve(k, row):\n    return [" + keys + "][k](*row)\n"
                record = wasm_judge.check(browser, src, tests)
                if record["status"] != "small_cases_passed":
                    bad = record.get("counterexample", {}).get("inputs", [0])[0]
                    raise ValueError((plans[bad], record))
                stats.update(batches=1, typed_forms=len(plans), vectors=len(tests))
                print(dict(stats), flush=True)
        finally:
            browser.close()
    return dict(stats)


if __name__ == "__main__":
    validate()
