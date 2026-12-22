"""Monotone windows with unseen pairs of constraints and requested statistics.

All teaching inputs are generated here. The reference enumerates substrings and
recomputes each statistic from scratch. The teaching implementation instead
updates a sliding window. The blind partition has no teaching source.
"""

from collections import Counter
from itertools import product
from random import Random
from typing import NamedTuple


class Spec(NamedTuple):
    metric: int
    lower: int
    bound: int
    output: int


def split(held):
    # One missing bound/statistic pair per row of the Latin square. Keep the
    # entire pair out even across different metrics to test nonlocal transfer.
    for values in product(range(6), range(2), range(4), range(4)):
        t = Spec(*values)
        if ((t.bound + t.output) % 4 == 0) == held:
            yield t


def descriptions(t):
    m, lower, bound, out = t
    phrases = (
        ("不同元素个数", "不同取值的数量", "里面有几种数"),
        ("重复元素的额外出现次数之和", "长度减去不同值的个数", "每种数的第一份不算，其余一共多少份"),
        ("至少出现两次的值的种数", "出现频数大于一的元素种类数", "有多少个不同数字出现过不止一次"),
        ("元素绝对值之和", "所有项取绝对值再相加", "把每项的正负号去掉后加起来"),
        ("零的个数", "等于0的项数", "有几个零"),
        ("奇数个数", "不是偶数的项数", "有几个数不能被二整除"),
    )[m]
    symbols = ("≥", "至少为", "不能低于") if lower else ("≤", "至多为", "不能超过")
    limits = ("k", "k+1", "1", "2")
    arg = "a,k" if bound < 2 else "a"
    argdesc = "和正整数k" if bound < 2 else ""
    extremum = "最短" if lower else "最长"
    goals = (
        f"返回符合条件的{extremum}非空连续子数组的长度",
        "返回满足要求的所有非空连续子数组的个数",
        "求所有合格非空连续片段的长度总和",
        f"有多少个不同的区间达到{extremum}长度，只返回这个个数",
    )
    alt = (
        f"只问{extremum}的能有多长",
        "问符合要求的片段有多少个",
        "每个合法段的长度都加起来，输出这个和",
        f"只数有多少段并列{extremum}",
    )
    cond = [m + sign + limits[bound] for m, sign in zip(phrases, symbols, strict=True)]
    ending = "不同位置分开计数，没有就返回0。要求时间O(n)。"
    return (
        f"给整数数组a{argdesc}。在所有非空连续区间中，要求{cond[0]}。{goals[out]}。{ending}用Python写solve({arg})。",
        f"给定一个整数序列a{argdesc}，考虑{cond[1]}的连续子数组。{goals[out]}。{ending}",
        f"实现solve({arg})。一列整数a{argdesc}。挑一段相邻的数，至少一个。看{cond[2]}。{alt[out]}。{ending}",
        f"请用Python实现solve，按题目变量顺序传参。输入整数数组a{argdesc}，{goals[out]}。子数组要满足{cond[1]}。{ending}",
    )


def teaching_source(t):
    if (t.bound + t.output) % 4 == 0:
        raise ValueError("no source for unseen constraint and output")
    m, lower, b, out = t
    args = "a, k" if b < 2 else "a"
    end = ("k", "k + 1", "1", "2")[b]
    include = ("freq[x] == 1", "freq[x] > 1", "freq[x] == 2", "abs(x)", "x == 0", "x % 2")[m]
    remove = ("freq[y] == 1", "freq[y] > 1", "freq[y] == 2", "abs(y)", "y == 0", "y % 2")[m]
    start = "    freq = {}\n" if m < 3 else ""
    add = "        freq[x] = freq.get(x, 0) + 1\n" if m < 3 else ""
    drop = "            freq[y] -= 1\n" if m < 3 else ""
    condition = "value >= limit" if lower else "value > limit"
    count = "left" if lower else "right - left + 1"
    span = "right - left + 2" if lower else "count"
    lengthsum = "count * (2 * right + 3 - count) // 2" if lower else "count * (count + 1) // 2"
    better = "<" if lower else ">"
    result = ("best", "number", "lengths", "ways")[out]
    return f"""def solve({args}):
    limit = {end}
{start}    left = 0
    value = 0
    best = 0
    ways = 0
    number = 0
    lengths = 0
    for right, x in enumerate(a):
{add}        value += {include}
        while left <= right and {condition}:
            y = a[left]
            value -= {remove}
{drop}            left += 1
        count = {count}
        if count:
            width = {span}
            number += count
            lengths += {lengthsum}
            if not best or width {better} best:
                best = width
                ways = 1
            elif width == best:
                ways += 1
    return {result}"""


def reference(t, args):
    m, lower, b, out = t
    a = args[0]
    k = args[1] if len(args) > 1 else 0
    threshold = (k, k + 1, 1, 2)[b]
    widths = []
    for i in range(len(a)):
        for j in range(i + 1, len(a) + 1):
            values = a[i:j]
            counts = Counter(values)
            measure = (
                len(counts),
                sum(n - 1 for n in counts.values()),
                sum(n >= 2 for n in counts.values()),
                sum(map(abs, values)),
                values.count(0),
                sum(x % 2 for x in values),
            )[m]
            if measure >= threshold if lower else measure <= threshold:
                widths.append(len(values))
    best = (min if lower else max)(widths, default=0)
    return (best, len(widths), sum(widths), widths.count(best))[out]


def vectors(t, seed):
    rng = Random(seed)
    examples = []
    for n in range(9):
        for a, k in (
            ([0] * n, 1),
            ([1, -3, 1, 2, 2, -3, 0, 5][:n], 2),
            ([rng.randint(-2, 2) for _ in range(n)], rng.randint(1, 9)),
            ([rng.randint(-1, 1) for _ in range(n)], rng.randint(1, 3)),
        ):
            args = [a, k] if t.bound < 2 else [a]
            examples.append((args, reference(t, args)))
    return examples


def rows():
    for spec in split(False):
        for text in descriptions(spec):
            yield text, teaching_source(spec), "monotone_windows"
