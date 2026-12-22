"""Synthetic DAG reductions. New algorithms share a recurrence but not transition rules.

Training examples contain source and independent brute-force checks. The held
partition returns statements alone until its one-shot predictions are sealed.
No evaluation problem collections are imported. The model does not import this
module at generation time.
"""

from itertools import combinations, product
from random import Random
from typing import NamedTuple


class Spec(NamedTuple):
    domain: int
    restriction: int
    cost: int
    direction: int
    output: int


def split(held):
    # A Latin square keeps each primitive and all pairs on both sides.
    for t in product(range(4), range(4), range(4), range(2), range(3)):
        if (sum(t) % 4 == 0) == held:
            yield Spec(*t)


INTRO = (
    "给非空整数数组a和正整数k。从下标0开始，只能向右跳到更高的下标，每次最多跳k格，到最后一个下标结束。",
    "给非空整数数组a和正整数k。将整个数组分成若干不重叠的连续非空块，每块长度不得超过k。",
    "给正整数n和无重边的有向边表edges，节点从0到n-1编号。每条边[u,v,w]满足u<v，w是整数。从0沿边走到n-1。",
    "给非空字符串s和正整数k，将整个串切成若干连续非空小段，单段长度最多k。",
)
VARIANT = (
    "一排高度记录在a中，至少一格。从左端走到右端，每步向右前进1到k格，k为正。",
    "把至少一个元素的整数列表a完整切段。每段最少1项，最多k项。不能跳过元素。",
    "一条航线只能从小号站到大号站。站点是0到n-1，n至少为1。路线记录edges给出起点、终点、整数权值三个数字，同一对站最多有一条路线。求从首站到末站的路径。",
    "将非空字符序列s完整拆成小串，每次取接下来一到k个字符，直到用尽。",
)
SHORT = (
    "非空数组a。由0递增选下标直到len(a)-1，相邻所选下标相差至多k。",
    "非空整型序列a从头到尾分块，块长在1到k之间。",
    "DAG的n个顶点为0..n-1，边edges内每项[u,v,w]表示u到v且权重为w，u<v，无平行边。从0走到n-1。",
    "非空字符串s无缝拆分，片段长度在1..k之间。",
)
RULES = (
    (
        "每步两端数值无大小限制",
        "每步落点的值须严格更大",
        "每步落点的值不得小于起点的值",
        "每步两端数值的奇偶性必须不同",
    ),
    ("块内数值不受限制", "每块之和必须为正数", "每块之和必须为偶数", "每块首尾元素必须相等"),
    ("所有边均可经过", "只能经过权值严格为正的边", "只能经过偶数权边", "只能经过权值不超过零的边"),
    ("段内字符不限", "每段的所有字符必须相同", "每段首尾必须相同", "每段首尾必须不同"),
)
PARAPHRASE = (
    ("随便落脚", "只能往数值更高处跳", "高度可以持平，不能下降", "一步必须在奇数与偶数间切换"),
    ("切点可自由安排", "段内元素加总要大于零", "一段中数字相加须能被2整除", "每段开头结尾的数要一致"),
    ("航线不另设限", "不允许非正权值", "禁止走权重为奇数的路线", "不能使用正权路线"),
    (
        "内容任意",
        "各个小串只能包含一种字符",
        "每段开头和结尾的字符必须相等",
        "每段第一位和最后一位不能相同",
    ),
)
COSTS = (
    ("跳到的值", "两端数值之差的绝对值", "两端数值的乘积", "1"),
    ("这块中最大的元素", "块内元素和的绝对值", "块内总和的平方", "1"),
    ("边权", "边权的绝对值", "权值平方", "1"),
    ("段长的平方", "不同字符的个数", "首尾字符相同记1，否则记0", "1"),
)
OPT = ("最小", "最大")
RETURN = (
    "只返回最优总分，无解时返回-1",
    "只返回达到最优的方案个数，无解时为0",
    "返回列表[最优总分,最优方案数]，无解时返回[-1,0]",
)
OUT = (
    "输出这个极值，若无方案则输出-1",
    "求达到该值的不同方案有多少种，没有就返回0",
    "把该值和达到该值的方案总数按此顺序放进列表，找不到就返回[-1,0]",
)


def statements(t):
    d, r, c, opt, out = t
    words = ("一次跳跃", "一块", "一条边", "一段")[d]
    name = ("a, k", "a, k", "n, edges", "s, k")[d]
    fun = f"solve({name})"
    how = OPT[opt]
    size = "要求时间O(n+m)，m为边数" if d == 2 else "要求时间O(n*k)，n为输入长度"
    term = "起点初始分数为零。" if d in (0, 2) else "每种切法各算一次。"
    value = COSTS[d][c]
    return (
        f"请实现Python函数{fun}。{INTRO[d]}{RULES[d][r]}。每{words}计分为{value}。{term}各次得分相加，总分越{how[1]}越好。{RETURN[out]}。{size}。",
        f"{VARIANT[d]}{PARAPHRASE[d][r]}。{words}的贡献是{value}。{term}要令贡献之和{how}。{OUT[out]}。用Python编写{fun}。{size}。",
        f"实现{fun}。{SHORT[d]}{RULES[d][r]}。{words}的分数为{value}。{term}求合计得分的{how}值。{OUT[out]}。{size}。",
        f"要让得分总和取得{how}值。{RETURN[out]}。{VARIANT[d]}{term}{words}会加上以下分数：{value}。{PARAPHRASE[d][r]}。{size}。只写{fun}代码。",
    )


def training_source(t):
    if sum(t) % 4 == 0:
        raise ValueError("held-out layouts have no teaching source")
    d, r, c, opt, out = t
    inputs = ("a, k", "a, k", "n, edges", "s, k")[d]
    prefix = (
        "    n = len(a)",
        "    n = len(a) + 1",
        "    back = [[] for _ in range(n)]\n    for u, v, w in edges:\n        back[v].append((u, w))",
        "    n = len(s) + 1",
    )[d]
    transition = (
        "        for j in range(max(0, i - k), i):",
        "        total = 0\n        high = a[i - 1]\n        for j in range(i - 1, max(-1, i - k - 1), -1):\n            total += a[j]\n            high = max(high, a[j])",
        "        for j, w in back[i]:",
        "        seen = set()\n        for j in range(i - 1, max(-1, i - k - 1), -1):\n            seen.add(s[j])",
    )[d]
    guard = (
        ("", "a[j] >= a[i]", "a[j] > a[i]", "a[j] % 2 == a[i] % 2"),
        ("", "total <= 0", "total % 2 != 0", "a[j] != a[i - 1]"),
        ("", "w <= 0", "w % 2 != 0", "w > 0"),
        ("", "len(seen) > 1", "s[j] != s[i - 1]", "s[j] == s[i - 1]"),
    )[d][r]
    clause = "            if " + guard + ":\n                continue\n" if guard else ""
    expr = (
        ("a[i]", "abs(a[j] - a[i])", "a[i] * a[j]", "1"),
        ("high", "abs(total)", "total * total", "1"),
        ("w", "abs(w)", "w * w", "1"),
        ("(i - j) ** 2", "len(seen)", "int(s[j] == s[i - 1])", "1"),
    )[d][c]
    answer = (
        "best[-1] if ways[-1] else -1",
        "ways[-1]",
        "[best[-1], ways[-1]] if ways[-1] else [-1, 0]",
    )[out]
    comparison = ("<", ">")[opt]
    return f"""def solve({inputs}):
{prefix}
    best = [None] * n
    ways = [0] * n
    best[0] = 0
    ways[0] = 1
    for i in range(1, n):
{transition}
{clause}            if not ways[j]:
                continue
            score = best[j] + {expr}
            if best[i] is None or score {comparison} best[i]:
                best[i] = score
                ways[i] = ways[j]
            elif best[i] == score:
                ways[i] += ways[j]
    return {answer}"""


def training():
    for spec in split(False):
        source = training_source(spec)
        for prompt in statements(spec):
            yield prompt, source, "dag_reduction"


def value(t, args):
    # Exhaustive subsequences of intermediate vertices or cut positions.
    d, r, c, opt, out = t
    seq, k = args
    last = seq - 1 if d == 2 else len(seq) - 1 if d == 0 else len(seq)
    if d == 2:
        edges = {(u, v): w for u, v, w in k}

    def weight(i, j):
        if d == 0:
            if j - i > k:
                return None
            x, y = seq[i], seq[j]
            if not (True, x < y, x <= y, (x + y) % 2 == 1)[r]:
                return None
            return (y, abs(y - x), x * y, 1)[c]
        if d == 2:
            if (i, j) not in edges:
                return None
            w = edges[i, j]
            if not (True, w > 0, w % 2 == 0, w <= 0)[r]:
                return None
            return (w, abs(w), w**2, 1)[c]
        block = seq[i:j]
        if len(block) > k:
            return None
        same = block[0] == block[-1]
        if d == 1:
            score = sum(block)
            if not (True, score > 0, score % 2 == 0, same)[r]:
                return None
            return (max(block), abs(score), score**2, 1)[c]
        if not (True, len(set(block)) == 1, same, not same)[r]:
            return None
        return (len(block) ** 2, len(set(block)), int(same), 1)[c]

    totals = [0] if last == 0 else []
    for size in range(last):
        for parts in combinations(range(1, last), size):
            path = [0, *parts, last]
            costs = [weight(i, j) for i, j in zip(path, path[1:])]
            if None not in costs:
                totals.append(sum(costs))
    best = (max if opt else min)(totals) if totals else -1
    count = totals.count(best)
    return (best, count, [best, count])[out]


def examples(t, seed=3517):
    rng = Random(seed + 331 * t.domain)
    d = t.domain
    tests = []
    for n in (1, 2, 3, 4, 5, 6, 7, 8):
        for mode in (0, 1, 2):
            if d == 2:
                edges = [
                    [u, v, rng.randint(-5, 5) if mode != 1 else 0]
                    for u in range(n)
                    for v in range(u + 1, n)
                    if rng.random() < (0.25, 1.0, 0.75)[mode]
                ]
                args = [n, edges]
            else:
                seq = [0] * n if mode == 1 else [rng.randint(-4, 4) for _ in range(n)]
                if d == 3:
                    seq = "".join(rng.choices("abca" if mode != 1 else "z", k=n))
                args = [seq, (1, n + 2, rng.randint(1, n))[mode]]
            tests.append((args, value(t, args)))
    return tests
