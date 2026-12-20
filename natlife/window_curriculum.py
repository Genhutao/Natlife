"""Chinese sliding-window exercises with deterministic compositional splits.

Each task has four phrasings.  Hold out whole combinations, including all
their phrasings, while keeping every individual choice in training.
"""

from functools import lru_cache
from itertools import product
from operator import ge, gt, le, lt
from random import Random

_CMP = {"<": lt, "<=": le, ">": gt, ">=": ge}
_WORDS = {"<": "小于", "<=": "不大于", ">": "大于", ">=": "不小于"}
_INVERSE = {"<": ">=", "<=": ">"}
_EXPR = {
    "raw": "x",
    "abs": "abs(x)",
    "vote": "(1 if x > 0 else -1)",
    "square": "x * x",
    "half": "x // 2",
}
_RULE = {
    "raw": "保留原值",
    "abs": "每个元素取绝对值",
    "vote": "正数改为1，其余改为-1",
    "square": "每个元素改为其平方",
    "half": "每个元素除以2后向下取整",
}


def _specs():
    # The prefix and spread splits withhold transform/output pairs.
    for args in product(("raw", "abs", "vote"), ("max", "min"), _CMP, ("count", "first", "last")):
        transform, _, _, output = args
        yield "window_prefix", args, (transform, output) in {("raw", "first"), ("vote", "last")}
    for args in product(("raw", "abs", "square", "half"), _INVERSE, ("count", "longest", "total")):
        transform, _, output = args
        yield "window_spread", args, (transform, output) in {("abs", "total"), ("square", "longest")}
    # The pivot split withholds tie rule/side/comparison triples.
    missing = {("first", "left", "<"), ("first", "right", ">="), ("last", "right", ">")}
    for args in product(("max", "min"), ("first", "last"), ("left", "right"), _CMP, ("count", "list")):
        yield "window_pivot", args, args[1:4] in missing


def _prefix_questions(transform, extreme, op, output):
    inputs = "依次传入整数数组a、正整数lo和hi（lo≤hi）、整数k。"
    rule = _RULE[transform]
    best = "最大" if extreme == "max" else "最小"
    cmp = _WORDS[op]
    goal = {
        "count": "返回达标右端点个数，无则返回0。",
        "first": "返回最小达标右端点下标，无则返回-1。",
        "last": "返回最大达标右端点下标，无则返回-1。",
    }[output]
    if (extreme == "max") == (op in (">", ">=")):
        condition = f"其中至少一段的和{cmp}k"
    else:
        condition = f"存在合法段且每一段的和都{cmp}k"
    tail = goal + "下标从0开始，数组可空，lo可超过数组长度，时间O(n)。"
    return (
        f"{inputs}{rule}。将长度在[lo,hi]的连续子数组按右端点分组。若非空组内各子数组的元素和的{best}值{cmp}k，该组右端点达标。{tail}",
        f"{inputs}{rule}。对每个位置，考察在此结束且长度从lo到hi（含）的连续段。若存在这样的段且段和的{best}值{cmp}k，该位置达标。{tail}",
        f"{inputs}{rule}。长度属于闭区间[lo,hi]的连续段视为合法。对每个右端点，只看以它结束的合法段。若{condition}，则该右端点达标。{tail}",
        f"{inputs}计分时{rule}。每个右端点的得分是以它为结尾、长度在[lo,hi]内的连续子数组之和中的{best}值。无候选则跳过，得分{cmp}k即达标。{tail}",
    )


def _prefix_code(transform, extreme, op, output):
    drop = ">=" if extreme == "max" else "<="
    initial = {"count": "    ans = 0\n", "first": "", "last": "    ans = -1\n"}[output]
    hit = {"count": "ans += 1", "first": "return r - 1", "last": "ans = r - 1"}[output]
    result = "-1" if output == "first" else "ans"
    return f"""def solve(a, lo, hi, k):
    from collections import deque
    prefix = [0]
    for x in a:
        prefix.append(prefix[-1] + {_EXPR[transform]})
    q = deque()
{initial}    for r in range(lo, len(prefix)):
        i = r - lo
        while q and q[0] < r - hi:
            q.popleft()
        while q and prefix[q[-1]] {drop} prefix[i]:
            q.pop()
        q.append(i)
        if prefix[r] - prefix[q[0]] {op} k:
            {hit}
    return {result}
"""


def _spread_questions(transform, op, output):
    inputs = "参数依次为可空整数数组a、整数k。"
    rule, cmp = _RULE[transform], _WORDS[op]
    goal = {
        "count": "返回合格区间个数。",
        "longest": "返回合格区间的最大长度。",
        "total": "返回所有合格区间的长度之和，重叠部分重复计入。",
    }[output]
    tail = goal + "没有合格区间时返回0，要求O(n)时间。"
    return (
        f"{inputs}{rule}。非空连续区间中最大值减最小值{cmp}k时合格。{tail}",
        f"{inputs}{rule}。若某个非空连续子数组的任意两个元素（允许同一位置）之差的绝对值都{cmp}k，则这个区间合格。{tail}",
        f"{inputs}考察所有非空连续段。先将段内元素按以下规则处理，{rule}。处理后极差（最大值与最小值之差）{cmp}k的区间为合格区间。{tail}",
        f"{inputs}{rule}。对每一对下标i≤j，取从i到j含两端的元素。它们的最大值与最小值之差{cmp}k就记区间合格。{tail}",
    )


def _spread_code(transform, op, output):
    values = "a" if transform == "raw" else f"[{_EXPR[transform]} for x in a]"
    update = {
        "count": "ans += size",
        "longest": "ans = max(ans, size)",
        "total": "ans += size * (size + 1) // 2",
    }[output]
    return f"""def solve(a, k):
    from collections import deque
    b = {values}
    low, high = deque(), deque()
    start = ans = 0
    for r, x in enumerate(b):
        while low and b[low[-1]] >= x:
            low.pop()
        while high and b[high[-1]] <= x:
            high.pop()
        low.append(r)
        high.append(r)
        while low and b[high[0]] - b[low[0]] {_INVERSE[op]} k:
            if low[0] == start:
                low.popleft()
            if high[0] == start:
                high.popleft()
            start += 1
        size = r - start + 1
        {update}
    return ans
"""


def _pivot_questions(extreme, tie, side, op, output):
    inputs = "按顺序给出可空整数数组a、正整数w、整数k。"
    value = "最大值" if extreme == "max" else "最小值"
    which = "最左" if tie == "first" else "最右"
    direction = "左" if side == "left" else "右"
    cmp = _WORDS[op]
    goal = (
        "返回命中窗口数，无则为0。"
        if output == "count"
        else "升序返回命中窗口的起点下标列表，无则返回空列表。"
    )
    tail = "不含选中元素，空和为0。" + goal + "下标从0开始，w可超过数组长度，时间O(n)。"
    return (
        f"{inputs}对每个长度为w的连续窗口，选中{value}出现的{which}位置。若窗内该位置{direction}侧的元素和{cmp}k，则命中。{tail}",
        f"{inputs}从左到右滑动宽为w的完整窗口。每次定位窗内{value}，并列取{which}者。只累加窗内它{direction}边的数，和{cmp}k就命中。{tail}",
        f"{inputs}枚举恰好含w项的连续子数组作为窗口。以{value}所在位置为界，相同值选{which}一个。窗口命中当且仅当界点{direction}侧的窗内元素总和{cmp}k。{tail}",
        f"{inputs}每段连续w个数构成一个窗口。取窗口中{which}的{value}所在下标p，仅看窗内p{direction}侧的部分。该部分总和{cmp}k时窗口命中。{tail}",
    )


def _pivot_code(extreme, tie, side, op, output):
    drop = ("<" if extreme == "max" else ">") + ("=" if tie == "last" else "")
    part = "prefix[q[0]] - prefix[start]" if side == "left" else "prefix[r + 1] - prefix[q[0] + 1]"
    initial, hit = ("0", "ans += 1") if output == "count" else ("[]", "ans.append(start)")
    return f"""def solve(a, w, k):
    from collections import deque
    prefix = [0]
    q = deque()
    ans = {initial}
    for r, x in enumerate(a):
        prefix.append(prefix[-1] + x)
        start = r - w + 1
        while q and q[0] < start:
            q.popleft()
        while q and a[q[-1]] {drop} x:
            q.pop()
        q.append(r)
        if start >= 0 and {part} {op} k:
            {hit}
    return ans
"""


def _values(a, transform):
    if transform == "raw":
        return a
    if transform == "abs":
        return list(map(abs, a))
    if transform == "vote":
        return [1 if x > 0 else -1 for x in a]
    if transform == "square":
        return [x**2 for x in a]
    return [divmod(x, 2)[0] for x in a]


def _prefix_answer(spec, a, lo, hi, k):
    transform, extreme, op, output = spec
    b = _values(a, transform)
    best = max if extreme == "max" else min
    hits = []
    for end in range(lo, len(b) + 1):
        scores = [sum(b[end - n : end]) for n in range(lo, min(hi, end) + 1)]
        if _CMP[op](best(scores), k):
            hits.append(end - 1)
    if output == "count":
        return len(hits)
    return hits[0 if output == "first" else -1] if hits else -1


def _spread_answer(spec, a, k):
    transform, op, output = spec
    b = _values(a, transform)
    lengths = []
    for i in range(len(b)):
        for end in range(i + 1, len(b) + 1):
            part = b[i:end]
            if _CMP[op](max(part) - min(part), k):
                lengths.append(len(part))
    if output == "longest":
        return max(lengths, default=0)
    return sum(lengths) if output == "total" else len(lengths)


def _pivot_answer(spec, a, w, k):
    extreme, tie, side, op, output = spec
    best = max if extreme == "max" else min
    hits = []
    for i in range(len(a) - w + 1):
        part = a[i : i + w]
        value = best(part)
        p = part.index(value) if tie == "first" else w - 1 - part[::-1].index(value)
        subtotal = sum(part[:p]) if side == "left" else sum(part[p + 1 :])
        if _CMP[op](subtotal, k):
            hits.append(i)
    return hits if output == "list" else len(hits)


_FAMILIES = {
    "window_prefix": (_prefix_questions, _prefix_code, _prefix_answer),
    "window_spread": (_spread_questions, _spread_code, _spread_answer),
    "window_pivot": (_pivot_questions, _pivot_code, _pivot_answer),
}


def samples(held_out=False):
    """Yield four (question, code, family) rows for each selected task."""
    for family, spec, held in _specs():
        if held == held_out:
            questions, program, _ = _FAMILIES[family]
            code = program(*spec)
            for question in questions(*spec):
                yield question, code, family


@lru_cache(maxsize=1)
def _catalog():
    return {_FAMILIES[name][1](*spec): (name, spec) for name, spec, _ in _specs()}


def _cases(family, seed):
    # Empty, oversized, singleton, ties, exact thresholds and expired extrema.
    edges = (
        ([], 1, 1, 0),
        ([0], 1, 1, 0),
        ([-3], 2, 3, -1),
        ([2, 2, 2, 2], 3, 3, 0),
        ([0, 0, 0], 1, 8, 0),
        ([-3, -1, -3, -1], 3, 4, -3),
        ([2, -2, 2, -2, 2], 3, 3, 0),
        ([3, 1, 3, 0, 3], 3, 4, 4),
        ([-4, 2, -4, 1], 4, 4, -2),
        ([5, 4, 3, 2, 1], 2, 3, 1),
        ([-5, -4, -3, -2, -1], 1, 2, 2),
        ([7, 0, -1, 0, 7, -2, 3], 3, 5, 7),
        ([4, 2, 2, -4, 2, 1], 2, 6, 3),
        ([-1, 2, -2], 1, 3, 4),
        ([-3, -3], 1, 2, -2),
        ([-1, 1], 1, 2, 0),
    )
    rng = Random(seed)
    random_cases = []
    for _ in range(16):
        n = rng.randint(1, 10)
        a = [rng.randint(-4, 4) for _ in range(n)]
        lo = rng.randint(1, n)
        random_cases.append((a, lo, rng.randint(lo, n + 2), rng.randint(-4, 8)))
    for a, lo, hi, k in (*edges, *random_cases):
        if family == "window_prefix":
            yield [a, lo, hi, k]
        elif family == "window_spread":
            yield [a, k]
        else:
            yield [a, lo, k]


def examples(code, seed=412):
    """Resolve an exact generated source string to cases without running it."""
    try:
        family, spec = _catalog()[code]
    except KeyError:
        raise ValueError("unknown window curriculum solution") from None
    reference = _FAMILIES[family][2]
    return [(args, reference(spec, *args)) for args in _cases(family, seed)]
