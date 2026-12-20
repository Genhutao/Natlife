"""Compositional Chinese programming tasks with small, independent oracles.

The split is made on combinations of choices before questions are rendered.
Reference examples only resolve exact, locally generated sources.
"""

from functools import lru_cache
from itertools import permutations, product
from random import Random

# KMP after a length-preserving normalization. A disjoint hit discards the
# partial border too, so the next possible start is beyond the entire match.
_NORMALIZE = {
    "exact": ("按原字符精确比较", ""),
    "case": ("两串均转为小写后比较", "s.lower(), p.lower()"),
    "digits": ("两串的数字字符都换成0再比较", "clean(s), clean(p)"),
    "sep": ("两串的短横线-都换成下划线_再比较", "s.replace('-', '_'), p.replace('-', '_')"),
    "vowels": ("两串的小写元音aeiou都换成a再比较", "clean(s), clean(p)"),
}
_MATCH_OUT = {
    "starts": ("按升序返回匹配起点列表，无则返回空列表", "[]", "ans.append(i - len(p) + 1)"),
    "count": ("返回匹配个数，无则返回0", "0", "ans += 1"),
    "sum": ("返回所有匹配起点下标之和，无则返回0", "0", "ans += i - len(p) + 1"),
    "last": ("返回最后一次匹配的起点，无则返回-1", "-1", "ans = i - len(p) + 1"),
}


def _match_questions(norm, overlap, output):
    rule = _NORMALIZE[norm][0]
    pick = "保留所有命中，允许重叠" if overlap else "按起点升序贪心保留与已保留区间不重叠的命中"
    advance = "只前进一位，允许重叠" if overlap else "跳过整个命中片段，不允许重叠"
    goal = _MATCH_OUT[output][0]
    tail = f"{goal}。下标从0开始，要求线性时间。"
    return (
        f"输入ASCII文本s和非空ASCII模式串p。{rule}。查找s中等于p的连续片段，{pick}。{tail}",
        f"日志s和检索词p均为ASCII串，p非空。{rule}。从左到右寻找p，每次命中后{advance}。{tail}",
        f"给定两个ASCII串s、p，p非空。在s中标记与p相同的子串作为命中。比较规则为{rule}。{pick}。{tail}",
        f"参数依次是ASCII串s及非空ASCII串p。{rule}。从最左端扫描s，当前位置能匹配完整p就记一次命中并{advance}，否则右移一位。{tail}",
    )


def _match_code(norm, overlap, output):
    convert = _NORMALIZE[norm][1]
    setup = ""
    if norm in ("digits", "vowels"):
        check, char = ("c.isdigit()", "0") if norm == "digits" else ("c in 'aeiou'", "a")
        setup = f"    def clean(t):\n        return ''.join('{char}' if {check} else c for c in t)\n"
    if convert:
        setup += f"    s, p = {convert}\n"
    _, initial, hit = _MATCH_OUT[output]
    restart = "fail[j - 1]" if overlap else "0"
    return f"""def solve(s, p):
{setup}    fail = [0] * len(p)
    j = 0
    for i in range(1, len(p)):
        while j and p[j] != p[i]:
            j = fail[j - 1]
        if p[j] == p[i]:
            j += 1
        fail[i] = j
    ans = {initial}
    j = 0
    for i, c in enumerate(s):
        while j and p[j] != c:
            j = fail[j - 1]
        if p[j] == c:
            j += 1
        if j == len(p):
            {hit}
            j = {restart}
    return ans
"""


def _match_answer(spec, s, p):
    norm, overlap, output = spec
    groups = {"digits": "0123456789", "sep": "_-", "vowels": "aeiou"}

    def equal(x, y):
        if norm == "case":
            return x.upper() == y.upper()
        chars = groups.get(norm, "")
        return x == y or (x in chars and y in chars)

    hits = []
    for start in range(len(s) - len(p) + 1):
        if not overlap and hits and start < hits[-1] + len(p):
            continue
        if all(equal(s[start + offset], c) for offset, c in enumerate(p)):
            hits.append(start)
    return {"starts": hits, "count": len(hits), "sum": sum(hits), "last": hits[-1] if hits else -1}[
        output
    ]


# The mask records the occupied jobs. Its popcount identifies the next worker.
_PAIR_COST = {
    "gap": ("|x-y|", "abs(x - y)"),
    "square": ("(x-y)的平方", "(x - y) ** 2"),
    "product": ("x与y的乘积", "x * y"),
    "xor": ("x与y的按位异或值", "(x ^ y)"),
    "shortfall": ("max(0,y-x)", "max(0, y - x)"),
}


def _assign_questions(cost, extreme, avoid, count):
    value = _PAIR_COST[cost][0]
    best = "最小" if extreme == "min" else "最大"
    rule = "禁止i=j的配对" if avoid else "允许i=j"
    goal = (
        f"返回[{best}总分,最优方案数]，按下标区分方案，无解返回[-1,0]"
        if count
        else f"返回{best}总分，无解返回-1"
    )
    head = "依次给定非负整数数组a、b，1≤len(a)≤len(b)=n≤14。"
    tail = f"配对x=a[i]与y=b[j]得分为{value}，{rule}。{goal}。要求O(n·2^n)时间。"
    return (
        f"{head}给每位工人a[i]分配一项任务b[j]，每项任务至多分配一次。各对分数相加。{tail}",
        f"{head}为a的每个下标i选取一个互不相同的b中下标j，总分等于所有配对得分之和。{tail}",
        f"{head}把a中全部人员一对一匹配到b的部分或全部岗位，岗位可空缺。累加匹配得分。{tail}",
        f"{head}从b的下标中选出长度为len(a)的无重复排列，与a逐项配对并求和计分。{tail}",
    )


def _assign_code(cost, extreme, avoid, count):
    value = _PAIR_COST[cost][1]
    skip = " or i == j" if avoid else ""
    better = "<" if extreme == "min" else ">"
    if count:
        initial, state = "(0, 1)", "(score, ways)"
        end = f"""                if key not in nxt or total {better} nxt[key][0]:
                    nxt[key] = (total, ways)
                elif total == nxt[key][0]:
                    nxt[key] = (total, ways + nxt[key][1])
        dp = nxt
    if not dp:
        return [-1, 0]
    best = {extreme}(v for v, w in dp.values())
    return [best, sum(w for v, w in dp.values() if v == best)]"""
    else:
        initial, state = "0", "score"
        end = f"""                if key not in nxt or total {better} nxt[key]:
                    nxt[key] = total
        dp = nxt
    return {extreme}(dp.values(), default=-1)"""
    return f"""def solve(a, b):
    dp = {{0: {initial}}}
    for i, x in enumerate(a):
        nxt = {{}}
        for mask, {state} in dp.items():
            for j, y in enumerate(b):
                bit = 1 << j
                if mask & bit{skip}:
                    continue
                key = mask | bit
                total = score + {value}
{end}
"""


def _assign_answer(spec, a, b):
    cost, extreme, avoid, count = spec

    def score(x, y):
        if cost == "gap":
            return max(x, y) - min(x, y)
        if cost == "square":
            return (x - y) * (x - y)
        if cost == "product":
            return x * y
        if cost == "xor":
            return (x | y) - (x & y)
        return y - x if y > x else 0

    scores = [
        sum(score(a[i], b[j]) for i, j in enumerate(js))
        for js in permutations(range(len(b)), len(a))
        if not avoid or all(i != j for i, j in enumerate(js))
    ]
    best = (min if extreme == "min" else max)(scores, default=-1)
    return [best, scores.count(best)] if count else best


# Merging consecutive groups. Every last split has two independent children.
_MERGE_FEE = {
    "total": ("x+y", "x + y"),
    "gap": ("|x-y|", "abs(x - y)"),
    "heavy": ("两者中的较大值", "max(x, y)"),
    "imbalance": ("(x-y)的平方", "(x - y) ** 2"),
    "square": ("(x+y)的平方", "(x + y) ** 2"),
}


def _merge_questions(fee, extreme, rotate, count):
    value = _MERGE_FEE[fee][0]
    best = "最小" if extreme == "min" else "最大"
    order = "先任选起点，按原顺序循环读一遍排成一行" if rotate else "按原顺序排成一行，不能旋转"
    distinct = "起点下标和括号结构" if rotate else "括号结构"
    goal = (
        f"返回[{best}总费用,最优方案数]，方案按{distinct}区分，不另计独立操作的先后"
        if count
        else f"返回{best}总费用"
    )
    head = f"输入非负整数数组a，长度n≥1。{order}。"
    tail = f"左右两部分的重量为x和y时，单次费用为{value}。{goal}。要求O(n³)时间。"
    return (
        f"{head}每次将相邻两堆合为一堆，重量相加，直到只剩一堆。{tail}",
        f"{head}对各项重量的加法表达式完全加括号，按括号执行两两相加并累积费用。{tail}",
        f"{head}相邻两个货包可合并，重量取和。重复此操作，把整行合成一个货包。{tail}",
        f"{head}将整行递归分为两个非空连续段，直至单项。每次分段计费，重量是段内元素和。{tail}",
    )


def _merge_code(fee, extreme, rotate, count):
    value = _MERGE_FEE[fee][1]
    values = "a + a[:-1]" if rotate else "a"
    better = "<" if extreme == "min" else ">"
    if count:
        initial = "(0, 1)"
        update = f"""                u, c = dp[i, k]
                v, d = dp[k, j]
                cost = u + v + {value}
                if best is None or cost {better} best:
                    best, ways = cost, c * d
                elif cost == best:
                    ways += c * d
            dp[i, j] = (best, ways)"""
        finish = f"""    best = {extreme}(v for v, w in roots)
    return [best, sum(w for v, w in roots if v == best)]"""
    else:
        initial = "0"
        update = f"""                cost = dp[i, k] + dp[k, j] + {value}
                if best is None or cost {better} best:
                    best = cost
            dp[i, j] = best"""
        finish = f"    return {extreme}(roots)"
    return f"""def solve(a):
    n = len(a)
    b = {values}
    prefix = [0]
    for x in b:
        prefix.append(prefix[-1] + x)
    dp = {{(i, i + 1): {initial} for i in range(len(b))}}
    for size in range(2, n + 1):
        for i in range(len(b) - size + 1):
            j = i + size
            best = None
            for k in range(i + 1, j):
                x = prefix[k] - prefix[i]
                y = prefix[j] - prefix[k]
{update}
    roots = [dp[i, i + n] for i in range(len(b) - n + 1)]
{finish}
"""


def _merge_answer(spec, a):
    # Enumerate legal postfix expressions by pushing a leaf or reducing the
    # top two operands. Each parenthesization has exactly one such expression.
    fee, extreme, rotate, count = spec
    scores = []
    for start in range(len(a) if rotate else 1):
        values = a[start:] + a[:start]
        states = [(0, (), 0)]
        while states:
            pos, stack, score = states.pop()
            if pos < len(values):
                states.append((pos + 1, stack + (values[pos],), score))
            elif len(stack) == 1:
                scores.append(score)
            if len(stack) >= 2:
                x, y = stack[-2:]
                total = x + y
                small, large = sorted((x, y))
                charge = {
                    "total": total,
                    "gap": large - small,
                    "heavy": large,
                    "imbalance": (large - small) ** 2,
                    "square": total * total,
                }[fee]
                states.append((pos, stack[:-2] + (total,), score + charge))
    best = (min if extreme == "min" else max)(scores)
    return [best, scores.count(best)] if count else best


# Sort queries by threshold and activate qualifying positions in a Fenwick tree.
_WEIGHT = {
    "count": ("合格位置个数", "1"),
    "raw": ("合格元素原值之和", "a[i]"),
    "magnitude": ("合格元素绝对值之和", "abs(a[i])"),
    "square": ("合格元素的平方和", "a[i] * a[i]"),
    "index": ("合格位置在整个数组中的下标之和", "i"),
}
_COMPARE = {"<": "小于", "<=": "不大于", ">": "大于", ">=": "不小于"}


def _offline_questions(weight, absolute, op):
    key = "绝对值" if absolute else "原值"
    relation = _COMPARE[op]
    result = _WEIGHT[weight][0]
    head = "依次输入整数数组a和查询列表q，每项为[l,r,k]，0≤l≤r<len(a)，k为整数。"
    tail = f"每次求{result}，无则记0。按查询原序返回答案列表。总时间O((n+m)log(n+m))，n、m为两表长度。"
    return (
        f"{head}在闭区间[l,r]内，元素{key}{relation}k的位置合格。{tail}",
        f"{head}对每条查询，从a[l]到a[r]含两端筛选出{key}{relation}k的合格元素。{tail}",
        f"{head}批量处理静态区间统计。若l≤i≤r且a[i]的{key}{relation}k，称i合格。{tail}",
        f"{head}每条记录只检查下标l至r（含）的部分，合格条件为元素的{key}{op}k。{tail}",
    )


def _offline_code(weight, absolute, op):
    value = _WEIGHT[weight][1]
    keys = "[abs(x) for x in a]" if absolute else "a"
    desc = ", reverse=True" if op.startswith(">") else ""
    return f"""def solve(a, q):
    n = len(a)
    keys = {keys}
    order = sorted(range(n), key=lambda i: keys[i]{desc})
    tree = [0] * (n + 1)
    def prefix(t):
        score = 0
        while t:
            score += tree[t]
            t -= t & -t
        return score
    ans = [0] * len(q)
    pos = 0
    for j in sorted(range(len(q)), key=lambda j: q[j][2]{desc}):
        l, r, k = q[j]
        while pos < n and keys[order[pos]] {op} k:
            i = order[pos]
            t = i + 1
            while t <= n:
                tree[t] += {value}
                t += t & -t
            pos += 1
        ans[j] = prefix(r + 1) - prefix(l)
    return ans
"""


def _offline_answer(spec, a, q):
    weight, absolute, op = spec
    result = []
    for left, right, bound in q:
        total = 0
        for i in range(left, right + 1):
            x = a[i]
            key = abs(x) if absolute else x
            if {"<": key < bound, "<=": key <= bound, ">": key > bound, ">=": key >= bound}[op]:
                total += {"count": 1, "raw": x, "magnitude": abs(x), "square": x**2, "index": i}[weight]
        result.append(total)
    return result


def _match_cases(rng):
    for text, pattern in (
        ("", "a"),
        ("abc", "bcde"),
        ("z", "z"),
        ("xxxxx", "xx"),
        ("abababa", "aba"),
        ("aaabaaaab", "aaab"),
        ("ABaBAba", "AbA"),
        ("abcDE1-abcdE2", "ABCDE1"),
        ("a19b007b4", "99"),
        ("/-_--_-", "__"),
        ("baeioua", "oo"),
        ("a_e-o0", "a-e"),
        ("1-2-3-4-5-", "1-2-"),
        ("..*..*.", ".*."),
        ("aBaBabA", "aba"),
        ("a\na\na\n", "a\na"),
    ):
        yield [text, pattern]
    for _ in range(16):
        word = "".join(rng.choice("aaAbBeio19_-") for _ in range(rng.randint(1, 5)))
        text = word * rng.randint(1, 4) + word[:-1]
        start = rng.randrange(len(text))
        pattern = text[start : start + rng.randint(1, 7)]
        yield [text, rng.choice((pattern, pattern.swapcase(), pattern + "a", word))]


def _assign_cases(rng):
    for a, b in (
        ([0], [0]),
        ([2], [5]),
        ([3], [0, 4]),
        ([2], [1, 3, 5]),
        ([4, 4], [4, 4]),
        ([3, 4], [1, 7]),
        ([2, 0], [2, 0, 7]),
        ([0, 0, 0], [0, 0, 0, 0]),
        ([1, 3], [4, 4, 4, 4]),
        ([1, 2, 3], [1, 2, 3]),
        ([1, 7, 2], [1, 7, 6, 0, 3]),
        ([6, 3, 2, 2], [5, 0, 6, 3]),
        ([3, 2, 1], [9, 8, 6, 5]),
        ([9, 8, 7], [2, 1, 0, 1]),
        ([8, 0], [2, 15, 7]),
        ([17, 9, 4], [2, 3, 31, 32, 16]),
    ):
        yield [a, b]
    for _ in range(16):
        m = rng.randint(1, 4)
        n = rng.randint(m, 6)
        yield [[rng.randrange(9) for _ in range(m)], [rng.randrange(9) for _ in range(n)]]


def _merge_cases(rng):
    for a in (
        [0],
        [9],
        [0, 0],
        [2, 7],
        [5, 0, 1],
        [1, 2, 3],
        [1, 9, 1],
        [2, 2, 2, 2],
        [0, 0, 0, 0, 0],
        [9, 1, 4, 0],
        [1, 1, 2, 3, 5],
        [3, 0, 3, 0, 3],
        [6, 3, 9, 2, 1],
        [8, 1, 2, 8],
        [100, 1, 1, 1, 1, 1],
        [1, 3, 7, 2, 6, 5],
    ):
        yield [a]
    for _ in range(16):
        yield [[rng.randrange(8) for _ in range(rng.randint(1, 6))]]


def _offline_cases(rng):
    yield [[], []]
    yield [[3], []]
    for a in (
        [0],
        [3],
        [-3],
        [1, 1, 1, 1],
        [-2, 2, -2, 2],
        [-1, 0, 1],
        [0, 0, 0, 0],
        [5, 2, -4, 3],
        [-4, -3, -2, -1],
        [7, 3, 7, 0, 3],
        [10, -10, 9, 2, -9],
        [1, 2, 3, 4, 5],
        [7, -7, 5, 5, 0],
        [0, -2, -2, -2, 4],
    ):
        r = len(a) - 1
        yield [
            a,
            [
                [0, r, a[0]],
                [r, r, abs(a[r])],
                [0, r, 0],
                [0, r, -11],
                [0, r, 11],
                [0, 0, a[0]],
                [0, r, a[0]],
                [r // 2, r, 2],
            ],
        ]
    for _ in range(16):
        n = rng.randint(1, 12)
        a = [rng.randint(-6, 6) for _ in range(n)]
        q = []
        for _ in range(rng.randint(2, 12)):
            left = rng.randrange(n)
            right = rng.randrange(left, n)
            k = rng.choice((a[left], abs(a[right]), rng.randint(-7, 7)))
            q.append([left, right, k])
        yield [a, q]


_FAMILIES = {
    "structured_match": (_match_questions, _match_code, _match_cases, _match_answer),
    "structured_assignment": (_assign_questions, _assign_code, _assign_cases, _assign_answer),
    "structured_merge": (_merge_questions, _merge_code, _merge_cases, _merge_answer),
    "structured_offline": (_offline_questions, _offline_code, _offline_cases, _offline_answer),
}


def _specs():
    # Cross five rules with four output/policy settings and one binary choice.
    # Hide four rule-setting pairs per family, each with both binary choices.
    flags = (False, True)
    extremes = ("min", "max")
    missing = {("exact", "starts"), ("case", "sum"), ("digits", "last"), ("sep", "count")}
    for spec in product(_NORMALIZE, flags, _MATCH_OUT):
        yield "structured_match", spec, (spec[0], spec[2]) in missing
    missing = {
        ("gap", True, True),
        ("square", False, True),
        ("product", True, False),
        ("xor", False, False),
    }
    for spec in product(_PAIR_COST, extremes, flags, flags):
        yield "structured_assignment", spec, (spec[0], *spec[2:]) in missing
    missing = {
        ("total", False, False),
        ("heavy", False, True),
        ("imbalance", True, False),
        ("square", True, True),
    }
    for spec in product(_MERGE_FEE, extremes, flags, flags):
        yield "structured_merge", spec, (spec[0], *spec[2:]) in missing
    missing = {("count", "<="), ("raw", ">"), ("magnitude", "<"), ("index", ">=")}
    for spec in product(_WEIGHT, flags, _COMPARE):
        yield "structured_offline", spec, (spec[0], spec[2]) in missing


def samples(heldout=False, *, held_out=None):
    """Yield (Chinese question, Python source, family) rows for one split.

    The held_out spelling is accepted for callers shared with window_curriculum.
    """
    if held_out is not None:
        heldout = held_out
    for family, spec, held in _specs():
        if held == heldout:
            questions, source, _, _ = _FAMILIES[family]
            program = source(*spec)
            for question in questions(*spec):
                yield question, program, family


@lru_cache(maxsize=1)
def _catalog():
    return {_FAMILIES[name][1](*spec): (name, spec) for name, spec, _ in _specs()}


def examples(program, seed=412):
    """Return fresh (argument list, expected result) pairs without running code."""
    try:
        name, spec = _catalog()[program]
    except KeyError:
        raise ValueError("unknown structured lessons solution") from None
    _, _, cases, answer = _FAMILIES[name]
    return [(args, answer(spec, *args)) for args in cases(Random(seed))]
