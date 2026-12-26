"""Post-training transfer check for the large, synthetic course.

The exact branch protocol is inherited from program_reason_run. The paired
wording, mathematical oracle and behavioral collision screen below are
evaluation-only. Nothing in this module is imported by a training entry point.
No generated program is executed by host Python.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import accumulate, combinations, groupby
from random import Random

import torch

from . import program_binder_run as base
from . import program_reason_run as run
from .continual import digest
from .induction_evidence import facts
from .order_concepts import canonical
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT
from .program_provenance import fingerprint
from .program_reason import VARIANTS
from .program_reason_course import plans, wording
from .program_reason_data import training
from .program_reason_fit import path

SEED = 631031
SUITE = "composition"
PAIRS = 200
CASES = 40
GROUPS = ("course_wording", "new_wording")
DOMAINS = (
    "array", "array", "array", "array", "array", "array", "matrix",
    "intervals", "text", "array", "graph", "array", "array", "graph",
)


def rewrite(key):
    """New explanations of each operation, with a different outer sentence."""
    stream, test, transform, reduction = key
    sources = (
        "原整数数组 xs 的各项，顺序不动",
        "从第二个数起，取整数数组 xs 的当前数减上一个数",
        "从起点到整数数组 xs 的各位置（包含当前位置）的累计和",
        "整数数组 xs 中每个位置的值在这一位及之前出现了几次",
        "把整数数组 xs 每两个紧挨着的值相加，按位置从左往右排",
        "依次看整数数组 xs，在每一位记下从开头到现在最大的数",
        "给整数二维数组 xs 的每一行算个合计，按原行次序排",
        "按 xs 的顺序，数出每组整数端点之间有多少个整数，左右端点都算",
        "将文本 xs 的相同字符的每个连续块换成它的字符数，依次排列",
        "给整数数组 xs 的每个下标打分，分数为到这里结束的严格递增子序列最多能有几项",
        "xs 是非空有向图的出边邻接表，编号从零算。按编号数出指向各结点的边数",
        "在整数数组 xs 内逐个看元素，记录与上一回出现它时相隔几个下标，头一回计 0",
        "对整数数组 xs 的每个数，从它左侧倒着找第一个比它大的数，记下从零算的位置，没有就记 -1",
        "xs 为非空有向图的出边邻接表，编号从零算。按编号列出从结点 0 到各点最少走几条边，走不到填 -1",
    )
    conditions = (
        "v 不能比 k 小",
        "v 必须严格小于 k",
        "去掉所有 v 等于 k 的情况",
        "v 的绝对值必须超过 k",
        "v 和 k 要么都是奇数，要么都是偶数",
    )
    transforms = (
        "原样用 v",
        "把 v 乘以它自己",
        "对 v 取绝对值",
        "从 v 中扣除 k",
    )
    returns = (
        "输出所有结果之和，没有结果则输出 0",
        "只要最大的结果，一个都没有就给 0",
        "只要最小的结果，一个都没有就给 0",
        "把全部结果按原先顺序放进一个列表返回",
        "统计一共有多少种不同的结果",
    )
    return (
        f"写函数 solve(xs,k)，其中 k 为整数。中间数据按以下方式取得：{sources[stream]}。"
        f"逐个考察中间值 v，筛选要求是{conditions[test]}。"
        f"对于符合条件的 v，{transforms[transform]}。{returns[reduction]}。"
    )


def questions(train):
    keys = list(plans(False, reserve=True))
    learned = set(plans(False))
    base.check(
        len(keys) == len(set(keys)) == PAIRS and not learned.intersection(keys),
        "course split changed",
    )
    texts = [wording(key, i % 3) for i, key in enumerate(keys)]
    texts += [rewrite(key) for key in keys]
    normalized = set(map(canonical, texts))
    base.check(
        len(normalized) == 2 * PAIRS
        and normalized.isdisjoint(canonical(q) for q, _, _ in train),
        "question exposure",
    )
    return texts, keys


def samples(domain):
    """Use identical inputs within each compatible domain for collision checks."""
    rng = Random(SEED + sorted(set(DOMAINS)).index(domain))
    samples = {
        "array": [[], [1], [0, 0, 0], [3, -2, 3, -2, 3], [-4, -2, 0, 2, 4]],
        "matrix": [[], [[]], [[-1], []], [[2, -3], [0]], [[2], [2], [1, 3]]],
        "intervals": [[], [[1, 1]], [[-4, 0]], [[0, 2], [0, 3]], [[-2, -1], [0, 0]]],
        "text": ["", "鼠", "xyx", "aabbbaa", "abacccca"],
        "graph": [[[]], [[0]], [[], [0]], [[1], [2], []], [[0, 1, 1], [0], [2]]],
    }[domain]
    result = list(zip(samples, (0, 1, -2, 3, 0), strict=True))
    for _ in range(CASES - len(samples)):
        n = rng.randint(1, 10)
        if domain == "array":
            xs = [rng.randint(-6, 6) for _ in range(n)]
        elif domain == "matrix":
            xs = [
                [rng.randint(-5, 5) for _ in range(rng.randrange(5))]
                for _ in range(n)
            ]
        elif domain == "intervals":
            xs = [sorted([rng.randint(-5, 5), rng.randint(-5, 5)]) for _ in range(n)]
        elif domain == "text":
            xs = "".join(rng.choice("aaabbc猫") for _ in range(2 * n))
        elif domain == "graph":
            xs = [[rng.randrange(n) for _ in range(rng.randrange(5))] for _ in range(n)]
        else:
            raise ValueError("unknown domain")
        result.append((xs, rng.randint(-5, 8)))
    return result


def observe(stream, xs):
    """Trusted spec. In particular LIS uses enumeration and distances use closure."""
    if stream == 0:
        return list(xs)
    if stream == 1:
        return [b - a for a, b in zip(xs, xs[1:])]
    if stream == 2:
        return list(accumulate(xs))
    if stream == 3:
        return [xs[: i + 1].count(x) for i, x in enumerate(xs)]
    if stream == 4:
        return [a + b for a, b in zip(xs, xs[1:])]
    if stream == 5:
        return list(accumulate(xs, max))
    if stream == 6:
        return [sum(row) for row in xs]
    if stream == 7:
        return [len(range(a, b + 1)) for a, b in xs]
    if stream == 8:
        return [len(list(block)) for _, block in groupby(xs)]
    if stream == 9:
        best = [0] * len(xs)
        for length in range(1, len(xs) + 1):
            for chain in combinations(range(len(xs)), length):
                if all(xs[i] < xs[j] for i, j in zip(chain, chain[1:])):
                    best[chain[-1]] = length
        return best
    if stream == 10:
        counts = Counter(v for row in xs for v in row)
        return [counts[i] for i in range(len(xs))]
    if stream == 11:
        return [
            next((i - j for j in range(i - 1, -1, -1) if xs[j] == x), 0)
            for i, x in enumerate(xs)
        ]
    if stream == 12:
        return [
            max((j for j in range(i) if xs[j] > x), default=-1)
            for i, x in enumerate(xs)
        ]
    if stream == 13:
        n = len(xs)
        costs = [
            [0 if i == j else 1 if j in row else n for j in range(n)]
            for i, row in enumerate(xs)
        ]
        for mid in range(n):
            for row in costs:
                for j in range(n):
                    row[j] = min(row[j], row[mid] + costs[mid][j])
        return [distance if distance < n else -1 for distance in costs[0]]
    raise ValueError("unknown stream")


def expected(key, observations, k):
    _, test, transform, reduction = key
    values = [
        (v, v**2, abs(v), v - k)[transform]
        for v in observations
        if (v >= k, v < k, v != k, abs(v) > k, v % 2 == k % 2)[test]
    ]
    return (
        sum(values), max(values, default=0), min(values, default=0),
        values, len(set(values)),
    )[reduction]


def problems(texts, keys):
    """Called only after verification of the sealed predictions."""
    observations = [
        [(xs, k, observe(i, xs)) for xs, k in samples(d)]
        for i, d in enumerate(DOMAINS)
    ]

    def vectors(key):
        return [
            ([xs, k], expected(key, values, k))
            for xs, k, values in observations[key[0]]
        ]

    seen = {(DOMAINS[p[0]], hashed(vectors(p))) for p in plans(False)}
    suite = []
    for i, (question, key) in enumerate(zip(texts, keys + keys, strict=True)):
        cases = vectors(key)
        extra = {
            "group": GROUPS[i // PAIRS],
            "index": i,
            "pair": i % PAIRS,
            "stream": key[0],
            "collision": (DOMAINS[key[0]], hashed(cases)) in seen,
        }
        suite.append((question, question, cases, extra))
    base.check(
        all(a[2] == b[2] for a, b in zip(suite[:PAIRS], suite[PAIRS:], strict=True)),
        "paired vectors drift",
    )
    return suite


def passed(row):
    return row["status"] == "small_cases_passed"


def metrics(rows):
    pairs = list(zip(rows[:PAIRS], rows[PAIRS:], strict=True))
    base.check(len(pairs) == PAIRS, "paired count drift")
    result = {}
    for i, group in enumerate(GROUPS):
        subset = [pair[i] for pair in pairs]
        result[group] = facts(subset, PAIRS, PAIRS * CASES)
    both = [(a, b) for a, b in pairs if passed(a) and passed(b)]
    result["paired"] = {
        "pairs": PAIRS,
        "both": len(both),
        "course_only": sum(passed(a) and not passed(b) for a, b in pairs),
        "new_only": sum(passed(b) and not passed(a) for a, b in pairs),
        "same_program": sum(a["answer"] == b["answer"] for a, b in pairs),
        "distinct_vectors": sum(not a["collision"] for a, _ in pairs),
        "both_distinct_vectors": sum(not a["collision"] for a, _ in both),
        "both_distinct_vectors_and_unmatched_programs": sum(
            not a["collision"]
            and not a["origin"]["overlap"]
            and not b["origin"]["overlap"]
            for a, b in both
        ),
    }
    return result


def artifacts(tag):
    return (
        path(tag, "_composition_seal.json"),
        path(tag, "_composition_receipt.json"),
        path(tag, "_composition.json", RESULTS),
    )


def materials(tag, texts, info, keys):
    manifest = run.materials(tag, SUITE, texts, info, hashed(keys))
    manifest["sources"]["program_reason_composition.py"] = digest(
        ROOT / "program_reason_composition.py"
    )
    return manifest


def seal(tag, texts, info, keys):
    file, receipt, report = artifacts(tag)
    if any(f.exists() for f in (file, receipt, report)):
        raise FileExistsError("already sealed")
    manifest = materials(tag, texts, info, keys)
    answers = run.generate(tag, texts)
    base.check(manifest == materials(tag, texts, info, keys), "source drift")
    stamp = base.once(file, {"manifest": manifest, "answers": answers})
    base.once(receipt, {"seal": stamp, "variants": list(VARIANTS), "suite": SUITE})
    print("sealed", stamp, len(texts), flush=True)


def verify(tag, texts, info, keys, *, audit=False):
    file, receipt, _ = artifacts(tag)
    stamp = digest(file)
    base.check(
        base.load(receipt) == {"seal": stamp, "variants": list(VARIANTS), "suite": SUITE},
        "receipt drift",
    )
    frozen = base.load(file)
    base.check(frozen["manifest"] == materials(tag, texts, info, keys), "manifest drift")
    answers = frozen["answers"]
    base.check(list(answers) == list(VARIANTS), "variant drift")
    for variant, rows in answers.items():
        for q, row in zip(texts, rows, strict=True):
            base.check(
                set(row) == {"question_sha256", "answer", "diag"}
                and row["question_sha256"] == fingerprint(q)
                and row["diag"]["mode"] == "program_reason_" + variant,
                "submission drift",
            )
    if audit:
        base.check(run.generate(tag, texts) == answers, "prediction drift")
    return stamp, frozen


def judge(tag, texts, info, keys, train, *, audit=False):
    _, _, report = artifacts(tag)
    if report.exists() and not audit:
        raise FileExistsError("use audit")
    stamp, frozen = verify(tag, texts, info, keys, audit=audit)
    suite = problems(texts, keys)
    views, logs, vectors = run.isolated_rows(
        tag, SUITE, stamp, frozen["answers"], suite, base.TrainingScreen(train), audit
    )
    summary = {
        "models": {k: metrics(rows) for k, rows in views.items()},
        "difference": run.paired_effects(views, [s[3]["group"] for s in suite], passed),
        "protocol": "200 held compositions of known operations, each in two wordings. "
        "One sealed answer per branch and wording. No execution feedback or pooling. "
        "Distinct vectors checks only this course on the finite inputs of the same domain.",
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
        "judgments": logs,
        "vectors": vectors,
        "manifest": frozen["manifest"],
        "seal": stamp,
    }
    base.check(verify(tag, texts, info, keys)[0] == stamp, "archive drift")
    if audit:
        base.check(base.load(report) == summary, "summary drift")
    else:
        base.once(report, summary)
    print("verified", report.name, digest(report), flush=True)
    for variant, stats in summary["models"].items():
        print(variant, stats["paired"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("seal", "judge", "audit"))
    cli.add_argument("tag")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info = training(False)
    texts, keys = questions(train)
    if args.step == "seal":
        seal(args.tag, texts, info, keys)
    else:
        judge(args.tag, texts, info, keys, train, audit=args.step == "audit")
