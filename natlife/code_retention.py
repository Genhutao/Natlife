"""Held-back phrasings of practised skills. Not independent challenge items."""

import argparse
import json
from itertools import combinations
from math import gcd
from pathlib import Path
from random import Random

from .batch_decode import chat_many, client_for
from .continual import digest
from .python_practice import SYSTEM
from .wasm_judge import check

TASKS = [
    ("请用 Python 实现函数 solve(a)，将字符串 a 倒过来返回。", lambda a: a[::-1]),
    ("用 Python 写函数 solve(a,b) 返回两个整数的最大公因数。", gcd),
    ("Python 函数 solve(a)，对整数数组 a 返回升序的不重复元素。", lambda a: sorted(set(a))),
    (
        "请用 Python 编写 solve(a) 计算数组 a 的所有前缀和，第一项必须是 0。",
        lambda a: [sum(a[:i]) for i in range(len(a) + 1)],
    ),
    (
        "请用 Python 写 solve(a,k)，找出 a 中总和恰为 k 的连续非空子数组有多少个。",
        lambda a, k: sum(sum(x) == k for x in parts(a)),
    ),
    (
        "写 Python 代码 solve(a)，给非空数组 a，确定最大的非空连续段之和。",
        lambda a: max(map(sum, parts(a))),
    ),
    (
        "Python 编程，solve(a,k) 返回列表 a 里每个长度 k 的相邻区间中的最大值，按区间顺序排列。",
        lambda a, k: [max(a[i : i + k]) for i in range(len(a) - k + 1)],
    ),
    (
        "请用 Python 实现 solve(a)，a 是价格表，最多一次股票交易，空仓开始和结束，求最大利润。",
        lambda a: max([0] + [y - x for x, y in combinations(a, 2)]),
    ),
    (
        "请用 Python 实现 solve(a,k)，整数数组 a 的所有长度正好是 k 的子段里，最大的元素总和是多少？",
        lambda a, k: max(sum(x) for x in parts(a) if len(x) == k),
    ),
    (
        "请用 Python 编写 solve(a,lo,hi) 统计数组中处于 lo 到 hi 之间的数的数量，包括上下界。",
        lambda a, lo, hi: sum(lo <= x <= hi for x in a),
    ),
    (
        "请用 Python 实现 solve(s,t)，字符串 s 中与 t 的字符计数相同的连续子串从哪些位置开始？返回升序下标列表。",
        lambda s, t: [i for i in range(len(s) - len(t) + 1) if sorted(s[i : i + len(t)]) == sorted(t)],
    ),
    (
        "用 Python 实现 solve(s,words)，请按原来顺序返回所有在正文 s 里出现的 words 项。",
        lambda s, words: [w for w in words if s.find(w) >= 0],
    ),
    (
        "Python 编程求解，solve(a) 计算多少对 i<j 有 a[i]>a[j]。规模很小。",
        lambda a: sum(x > y for x, y in combinations(a, 2)),
    ),
    (
        "用 Python 写 solve(a,k)，返回正整数列表 a 中按从小到大排序的第 k 项。",
        lambda a, k: sorted(a)[k - 1],
    ),
    ("给出 Python 函数 solve(s,t)，求在 s 里第一次找到 t 的下标，找不到记 -1。", lambda s, t: s.find(t)),
    (
        "Python 实现 solve(a,lo,hi)，求索引对 i<j 的数量，两数相加需在闭区间 [lo,hi] 中。",
        lambda a, lo, hi: sum(lo <= x + y <= hi for x, y in combinations(a, 2)),
    ),
]


def parts(a):
    for i in range(len(a)):
        for j in range(i + 1, len(a) + 1):
            yield a[i:j]


def cases(index):
    r = Random(317 + index)
    for _ in range(32):
        size = r.randint(1, 12)
        a = [r.randint(-5, 5) for _ in range(size)]
        k = r.randint(1, size)
        word = lambda: "".join(r.choices("abc", k=r.randint(1, 4)))
        s = word() + word()
        if index == 0:
            args = [s]
        elif index == 1:
            args = [size * 3, k * 3]
        elif index == 4:
            args = [a, r.randint(-3, 3)]
        elif index in (6, 8, 13):
            args = [[abs(x) + 1 for x in a] if index == 13 else a, k]
        elif index in (9, 15):
            args = [a, *sorted([r.randint(-6, 6), r.randint(-6, 6)])]
        elif index in (10, 14):
            args = [s, word()]
        elif index == 11:
            args = [s, [word(), s[0], s[-2:], word()]]
        elif index == 7:
            args = [[abs(x) for x in a]]
        else:
            args = [a]
        yield args, TASKS[index][1](*args)


def run(path):
    model = client_for(path, 4)
    prompts = [[dict(role="system", content=SYSTEM), dict(role="user", content=t)] for t, _ in TASKS]
    answers = chat_many(model, prompts, 512, batch_size=5)
    report = dict(sha256=digest(path), audit=model.fw.finish_audit(), cases=[])
    del model
    return evaluate(path, report, answers)


def replay(path):
    """Recheck the same frozen outputs after a judge change."""
    old = json.loads(Path(f"natlife/results/retention_{path.stem}.json").read_text(encoding="utf8"))
    if old["sha256"] != digest(path) or [row["question"] for row in old["cases"]] != [
        q for q, _ in TASKS
    ]:
        raise ValueError("weights or questions changed")
    return evaluate(
        path,
        dict(sha256=old["sha256"], audit=old["audit"], cases=[]),
        [r["answer"] for r in old["cases"]],
    )


def evaluate(path, report, answers):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            for i, (task, answer) in enumerate(zip(TASKS, answers, strict=True)):
                row = check(browser, answer, list(cases(i)))
                row.update(question=task[0], answer=answer, group="prior" if i < 8 else "additional")
                print(path.stem, i, row["status"], row["passed"], flush=True)
                report["cases"].append(row)
        finally:
            browser.close()
    report["passed"] = {
        group: sum(
            row["status"] == "small_cases_passed" and row["group"] == group for row in report["cases"]
        )
        for group in ("prior", "additional")
    }
    Path(f"natlife/results/retention_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(path.stem, report["passed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    (replay if args.replay else run)(args.adapter)
