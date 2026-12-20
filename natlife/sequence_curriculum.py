"""Compositional sequence tasks with a deterministic split and exhaustive oracles."""

from itertools import combinations, product
from operator import eq, ge, le, lt, ne
from random import Random
from typing import NamedTuple

__all__ = ["samples", "examples"]


class _Task(NamedTuple):
    family: str
    rule: int
    score: int
    goal: str

    @property
    def text(self):
        return self.family in ("seq_align", "seq_embed")

    @property
    def held_out(self):
        # Withhold a whole matching of rule/score pairs across both goals
        # and all families. Each individual factor occurs on both sides.
        return self.score == (self.rule + 2) % 5


_NUM_RULES = (
    ("a[j] < a[i]", "前值小于后值"),
    ("a[j] <= a[i]", "前值不大于后值"),
    ("a[j] != a[i]", "两值不同"),
    ("(a[i] - a[j]) % 2 == 1", "两值奇偶不同"),
    ("abs(a[i] - a[j]) <= 1", "两值之差的绝对值至多为1"),
)
_TEXT_RULES = (
    ("s[i] == t[j]", "两字母相同"),
    ("s[i] != t[j]", "两字母不同"),
    ("s[i] < t[j]", "s[i]在字母表中早于t[j]"),
    ("s[i] >= t[j]", "s[i]在字母表中不早于t[j]"),
    ("abs(ord(s[i]) - ord(t[j])) == 1", "两字母在英文字母表中相邻"),
)
_NUM_SCORES = ("w[i]", "w[i] + i", "w[i] - i", "w[i] * a[i]", "w[i] + a[i]")
_TEXT_SCORES = ("w[i]", "w[i] + i", "w[i] - i", "w[i] * (j + 1)", "w[i] - abs(i - j)")


def _program(task):
    rule = (_TEXT_RULES if task.text else _NUM_RULES)[task.rule][0]
    value = (_TEXT_SCORES if task.text else _NUM_SCORES)[task.score]
    opt = task.goal
    better = ">" if opt == "max" else "<"
    if task.family == "seq_chain":
        return f"""def solve(a, w):
    dp = []
    for i in range(len(a)):
        best = 0
        for j in range(i):
            if {rule}:
                best = {opt}(best, dp[j])
        dp.append(best + {value})
    return {opt}(dp) if dp else 0"""
    if task.family == "seq_path":
        return f"""def solve(a, w, k):
    n = len(a)
    dp = [None] * n
    for i in range(n):
        best = 0 if i == 0 else None
        for j in range(max(0, i - k), i):
            if dp[j] is not None and {rule}:
                if best is None or dp[j] {better} best:
                    best = dp[j]
        if best is not None:
            dp[i] = best + {value}
    return dp[-1] if dp and dp[-1] is not None else 0"""
    if task.family == "seq_align":
        return f"""def solve(s, t, w):
    m = len(t)
    prev = [0] * (m + 1)
    for i in range(len(s)):
        row = [0] * (m + 1)
        for j in range(m):
            row[j + 1] = {opt}(row[j], prev[j + 1])
            if {rule}:
                row[j + 1] = {opt}(row[j + 1], prev[j] + {value})
        prev = row
    return prev[m]"""
    return f"""def solve(s, t, w):
    m = len(t)
    dp = [0] + [None] * m
    for i in range(len(s)):
        for j in range(m - 1, -1, -1):
            if dp[j] is not None and {rule}:
                score = dp[j] + {value}
                if dp[j + 1] is None or score {better} dp[j + 1]:
                    dp[j + 1] = score
    return dp[m] if dp[m] is not None else 0"""


_STEMS = {
    "seq_chain": (
        "依次输入a、w。选a的一个非空子序列，相邻所选下标j<i须满足{rule}。",
        "参数先a后w。从a中保序留下至少一项，留下的相邻两项要求{rule}。",
        "给定参数(a,w)。取严格递增的非空下标序列，每对相邻下标j、i满足{rule}。",
        "依次给出a和w。可从a删去任意项但不能删光，余下相邻项须{rule}。",
    ),
    "seq_path": (
        "依次输入a、w、k。从0跳到n-1，每跳从j到i须有1≤i-j≤k且{rule}。",
        "参数为(a,w,k)。从a首项跳到末项，每次向右跳1到k格，起落两项要求{rule}。",
        "按a、w、k顺序传参。由下标0到n-1，允许从j跳至i当且仅当1≤i-j≤k且{rule}。",
        "依次给出a、w、k。由首项向右跳至尾项，每跳1至k格，连续访问的两项须{rule}。",
    ),
    "seq_align": (
        "依次输入s、t、w。两串选等长子序列按序配对，可空选。每对满足{rule}。",
        "参数为(s,t,w)。可从两串删去任意字符至等长，允许删空。余串对应字符须满足{rule}。",
        "按s、t、w顺序传参。选若干下标对(i,j)，可不选。i、j各自严格递增，且{rule}。",
        "依次给s、t和w。各保序选等量字符逐一配对，可全不选。每对须满足{rule}。",
    ),
    "seq_embed": (
        "依次输入s、t、w。用s的一个子序列与整个t按序一一配对。每对满足{rule}。",
        "参数为(s,t,w)。从s删去任意字符使其与t等长。余串与t的对应字符须满足{rule}。",
        "按s、t、w顺序传参。给t的每个下标j依次选s的下标i，使i严格递增且{rule}。",
        "依次给s、t和w。用s的子序列依次匹配t的全部字符，每对须满足{rule}。",
    ),
}


def _questions(task):
    expr, words = (_TEXT_RULES if task.text else _NUM_RULES)[task.rule]
    score = (_TEXT_SCORES if task.text else _NUM_SCORES)[task.score].replace(" ", "")
    goal = "最大" if task.goal == "max" else "最小"
    if task.text:
        bounds = "s、t为长n、m的小写英文串，n,m≤400。w含n个[-99,99]内整数。"
        item = "原串s[i]配t[j]"
        time = "O(nm+n+m)"
        empty = "空串或无解返回0"
    else:
        bounds = "a、w是长度n≤400的整数数组，元素在[-99,99]内。"
        item = "原位置i"
        time = "O(n²)"
        empty = "空数组返回0"
        if task.family == "seq_path":
            bounds += "k为1至400的整数。含首尾在内，每个访问点计一次。"
            time = "O(nk)"
            empty = "空数组或不可达返回0"
    endings = (
        f"下标从0起，{item}得{score}分。求{goal}总分。{empty}。时间{time}。",
        f"下标从0起，{item}计分为{score}。返回总分的{goal}值。{empty}。时间限{time}。",
        f"按0起始下标，{item}贡献{score}。返回{goal}总分。{empty}。时间{time}。",
        f"用从0开始的下标，{item}得分为{score}。求总分{goal}值。{empty}。时间{time}。",
    )
    for i, stem in enumerate(_STEMS[task.family]):
        rule = expr.replace(" ", "") if i % 2 == 0 else words
        yield stem.format(rule=rule) + bounds + endings[i]


_TASKS = {
    _program(task): task
    for task in map(_Task._make, product(_STEMS, range(5), range(5), ("max", "min")))
}


def samples(held_out=False):
    """Yield (Chinese question, standalone solve source, family) for one split."""
    for code, task in _TASKS.items():
        if task.held_out == held_out:
            for question in _questions(task):
                yield question, code, task.family


def _number_cases(rng):
    # Each triple can serve both the unrestricted and jump-limited tasks.
    yield [], [], 1
    yield [0], [-9], 1
    yield [-99], [99], 400
    yield [2, 2], [2, -7], 1
    yield [0, 4], [-8, -6], 2
    yield [3, 2, 1], [3, 4, 5], 1
    yield [-2, -1, 0, 1], [-9, -8, -3, -4], 1
    yield [-2, -1, 0, 1], [9, 8, 3, 4], 3
    yield [1, -3, 2, 3], [0, 12, -9, 0], 2
    yield [2, 1, 2, 1, 2], [-8, 0, -4, 1, 8], 400
    yield [-3, -3, -2, -1, -1, 3], [3, 8, -1, 5, -7, 1], 2
    yield [0, 1, 2, 3, 4], [0, 0, 0, 0, 0], 2
    for _ in range(12):
        n = rng.randint(2, 7)
        a = [rng.randint(-3, 3) for _ in range(n)]
        w = [rng.randint(-9, 9) for _ in range(n)]
        yield a, w, rng.randint(1, n)


def _string_cases(rng):
    yield "", "", []
    yield "", "a", []
    yield "abc", "", [4, 0, -7]
    yield "a", "a", [-99]
    yield "z", "a", [99]
    yield "a", "aa", [7]
    yield "aaa", "aa", [-6, -1, -5]
    yield "abc", "bcd", [-5, -6, -4]
    yield "aba", "ba", [7, -3, 9]
    yield "aaaa", "bb", [1, 3, 4, 8]
    yield "dcba", "ab", [0, 0, 0, 0]
    yield "abbca", "abc", [3, -8, 2, 0, -5]
    for _ in range(12):
        s = "".join(rng.choices("abcd", k=rng.randint(1, 6)))
        t = "".join(rng.choices("abcd", k=rng.randint(1, 5)))
        yield s, t, [rng.randint(-9, 9) for _ in s]


def _number_totals(task, a, w, k):
    """Enumerate every nonempty selection, with no dynamic programming."""
    allowed = (lt, le, ne, lambda x, y: x % 2 != y % 2, lambda x, y: y - 1 <= x <= y + 1)
    match = allowed[task.rule]
    points = [(v, v + i, v - i, v * a[i], v + a[i])[task.score] for i, v in enumerate(w)]
    for size in range(1, len(a) + 1):
        for chosen in combinations(range(len(a)), size):
            if task.family == "seq_path":
                if chosen[0] != 0 or chosen[-1] != len(a) - 1:
                    continue
                if any(y - x > k for x, y in zip(chosen, chosen[1:])):
                    continue
            if all(match(a[x], a[y]) for x, y in zip(chosen, chosen[1:])):
                yield sum(points[i] for i in chosen)


def _string_totals(task, s, t, w):
    """Try all ordered pairs of index subsets, including the empty alignment."""
    letters = "abcdefghijklmnopqrstuvwxyz"

    def adjacent(x, y):
        return abs(letters.index(x) - letters.index(y)) == 1

    match = (eq, ne, lt, ge, adjacent)[task.rule]
    sizes = (len(t),) if task.family == "seq_embed" else range(min(len(s), len(t)) + 1)
    for size in sizes:
        for left in combinations(range(len(s)), size):
            for right in combinations(range(len(t)), size):
                if all(match(s[i], t[j]) for i, j in zip(left, right)):
                    total = 0
                    for i, j in zip(left, right):
                        v = w[i]
                        total += (v, v + i, v - i, v * (1 + j), v - abs(i - j))[task.score]
                    yield total


def examples(code, seed=412):
    """Return small (argument list, expected integer) pairs for a known source.

    Source is only a dictionary key. The exhaustive references operate directly
    on the task's factors and never run the supplied program.
    """
    if code not in _TASKS:
        raise ValueError("unknown sequence curriculum source")
    task = _TASKS[code]
    rng = Random(seed)
    opt = max if task.goal == "max" else min
    if task.text:
        return [
            ([s, t, w], opt(_string_totals(task, s, t, w), default=0)) for s, t, w in _string_cases(rng)
        ]
    return [
        (
            [a, w, k] if task.family == "seq_path" else [a, w],
            opt(_number_totals(task, a, w, k), default=0),
        )
        for a, w, k in _number_cases(rng)
    ]
