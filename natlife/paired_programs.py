"""Two-stage practice for N1. Source is inert data, never imported or executed.

The split removes whole (algorithm family, downstream operation) blocks.
Both first-stage variants see the same input cases. The small-instance
references enumerate possibilities or use simpler, independent algorithms.
"""

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from textwrap import dedent, indent


@dataclass(frozen=True)
class PairedProgram:
    family: str
    first: str
    second: str
    questions: tuple[str, ...]
    source: str
    heldout: bool
    cases: tuple[tuple[list, object], ...]


@dataclass(frozen=True)
class _Stage:
    name: str
    descriptions: tuple[str, str, str]
    body: str


def _window(low):
    goal, op = ("最小", ">=") if low else ("最大", "<=")
    return _Stage(
        "window_min" if low else "window_max",
        (
            f"整数数组a中每段长度为正整数k的连续区间取{goal}值，按左端点从小到大组成b。",
            f"把宽为k的窗口逐格滑过整数列表a，每个完整窗口记下其中{goal}的数，记录依次放入b。k为正。",
            f"给定整数表a和正整数k。若k超过表长，b为空，否则b[i]是a[i:i+k]的{goal}值，i从0遍历至len(a)-k。",
        ),
        f"""
        from collections import deque
        q = deque()
        b = []
        for i, x in enumerate(a):
            if q and q[0] <= i - k:
                q.popleft()
            while q and a[q[-1]] {op} x:
                q.pop()
            q.append(i)
            if i + 1 >= k:
                b.append(a[q[0]])
        """,
    )


def _subsequence(equal):
    order, rel, func = (
        ("非递减", "不大于", "bisect_right") if equal else ("严格递增", "小于", "bisect_left")
    )
    return _Stage(
        "ending_weak" if equal else "ending_strict",
        (
            f"对整数数组a的每个下标i，b[i]为必须以第i项结尾的最长{order}子序列长度。",
            f"从整数表a中按原顺序挑数，允许跳过任意项。每个数须{rel}下一个。逐个指定末项的位置，能选的最多项数按位置记作b。",
            f"a是整数序列。逐一考察非空前缀，保留其末项，删除尽可能少的其他项使之{order}。按前缀长度升序把剩余项数写入b。",
        ),
        f"""
        from bisect import {func}
        d = []
        b = []
        for x in a:
            i = {func}(d, x)
            if i == len(d):
                d.append(x)
            else:
                d[i] = x
            b.append(i + 1)
        """,
    )


def _previous(smaller):
    comp, op, pop = ("小", "<", ">=") if smaller else ("大", ">", "<=")
    return _Stage(
        "previous_smaller" if smaller else "previous_greater",
        (
            f"给定整数数组a，对每项在它左侧找最近的严格更{comp}值。b按原顺序记录两项的下标差，找不到记0。",
            f"按时间列出的整数读数a中，每天回头找上一次读数比今天{comp}的日子。把相隔天数依次记入b，若无则填0。",
            f"对整数列表a中的每个位置i，令j为满足j<i且a[j]{op}a[i]的最大下标。有这样的j时b[i]=i-j，否则b[i]=0。",
        ),
        f"""
        b = []
        stack = []
        for i, x in enumerate(a):
            while stack and a[stack[-1]] {pop} x:
                stack.pop()
            b.append(i - stack[-1] if stack else 0)
            stack.append(i)
        """,
    )


def _tree(positive):
    metric = "所有正点权之和（没有则为0）" if positive else "所有点权的代数和"
    quantity = "先将每个负数改为0" if positive else "保留整数权值的正负号"
    op = "max(0, x)" if positive else "x"
    return _Stage(
        "subtree_positive" if positive else "subtree_sum",
        (
            f"树有n个点，整数点权为a。parent[0]=-1，其余点i的父亲满足0<=parent[i]<i。b[i]为以i为根的子树内{metric}。",
            f"部门编号从0开始，除总部0外，部门i直属于编号更小的parent[i]，parent[0]=-1。各部门账目为a。{quantity}，再按部门编号依次统计自身及全部下属的总额，形成b。",
            f"给非空整数列表a和等长父节点表parent，0号为根，父编号小于子编号，根的父编号记为-1。对每个点及其全部后代计算{metric}，结果按点号升序排成b。",
        ),
        f"""
        b = [{op} for x in a]
        for i in range(len(a) - 1, 0, -1):
            b[parent[i]] += b[i]
        """,
    )


def _border(suffix):
    part, sl = ("后缀", "a[i:]") if suffix else ("前缀", "a[:i+1]")
    order = "由长到短" if suffix else "由短到长"
    data = "a[::-1]" if suffix else "a"
    finish = "b.reverse()" if suffix else ""
    return _Stage(
        "border_suffix" if suffix else "border_prefix",
        (
            f"枚举整数数组a所有非空{part}，{order}排列。每段的最长相等真前后缀长度依次构成b。允许重叠，无匹配算0。",
            f"遍历整数表a中各下标i，令t={sl}。b[i]是在t的开头和结尾能同时读到的同一串数的最长长度，必须比t短，可以重叠或为空。",
            f"整数序列a的非空{part}按长度{order}处理。每次取当前序列首尾各k项，要求两串完全一样，k可为0但不能取整段长度。各次最大的k依次组成b。",
        ),
        f"""
        s = {data}
        b = [0] * len(s)
        for i in range(1, len(s)):
            j = b[i - 1]
            while j and s[i] != s[j]:
                j = b[j - 1]
            if s[i] == s[j]:
                j += 1
            b[i] = j
        {finish}
        """,
    )


def _distance(inward):
    path, travel, edge = (
        ("从i到s", "去往中心s", "v, u") if inward else ("从s到i", "从中心s出发抵达该站", "u, v")
    )
    return _Stage(
        "distance_to" if inward else "distance_from",
        (
            f"有向图有n个点，编号0到n-1。edges中每项[u,v]表示u到v的边。给定点s，b[i]为{path}最少经过的边数，不通记-1。",
            f"n个站从0编号，edges列出单向直达线路[起点,终点]。对每站求{travel}至少要乘几段线路，原地为0，无法到达则为-1。按站号把结果放入b。",
            f"给定n、单向边表edges和指定顶点s。对0<=i<n，令b[i]为{path}的最短路长，每条边[u,v]只允许u走向v，代价为1。无路填-1。",
        ),
        f"""
        from collections import deque
        g = [[] for _ in range(n)]
        for {edge} in edges:
            g[u].append(v)
        b = [-1] * n
        b[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in g[u]:
                if b[v] < 0:
                    b[v] = b[u] + 1
                    q.append(v)
        """,
    )


def _rank(larger):
    op, comp, reverse = (">", "高", "True") if larger else ("<", "低", "False")
    return _Stage(
        "rank_greater" if larger else "rank_less",
        (
            f"对整数数组a的每个下标i，令b[i]等于满足0<=j<i且a[j]{op}a[i]的下标j的个数。",
            f"历次整数得分按时间排为a。每次统计之前比这一次得分{comp}的次数，平分不算。按时间依次得到列表b。",
            f"从左至右读整数序列a，每读入一个x就数出此前的项中有几个值满足该值{op}x，重复出现的按次数算。将每次的计数依次记作b。",
        ),
        f"""
        rank = {{x: i + 1 for i, x in enumerate(sorted(set(a), reverse={reverse}))}}
        d = [0] * (len(rank) + 1)
        b = []
        for x in a:
            i = rank[x] - 1
            s = 0
            while i:
                s += d[i]
                i -= i & -i
            b.append(s)
            i = rank[x]
            while i < len(d):
                d[i] += 1
                i += i & -i
        """,
    )


def _component(weighted):
    goal = "点权总和" if weighted else "顶点个数"
    description = "资源总量" if weighted else "站点数量"
    initial = "a[:]" if weighted else "[1] * n"
    return _Stage(
        "component_sum" if weighted else "component_size",
        (
            f"无向图顶点从0编号，整数点权为a，初始无边。逐条加入edges中的边[u,v]。每次加边后，记录u所在连通分量的{goal}，形成b。",
            f"若干孤立站点的资源为整数数组a，站号即下标。依次铺设edges中的双向线路[u,v]，每铺完一条就统计此时从u能到达的所有站点的{description}，包括自身。各次记录组成b。",
            f"给定整数点权表a，点号0至len(a)-1。依次考察无向边表edges的非空前缀。取当前前缀中最后一条边的首端点，按前缀长度升序把该点所属连通块的{goal}写入b。",
        ),
        f"""
        n = len(a)
        parent = list(range(n))
        size = [1] * n
        d = {initial}
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        b = []
        for u, v in edges:
            x, y = find(u), find(v)
            if size[x] < size[y]:
                x, y = y, x
            if x != y:
                parent[y] = x
                size[x] += size[y]
                d[x] += d[y]
            b.append(d[x])
        """,
    )


_FIRST = (
    (_window, "a, k"),
    (_subsequence, "a"),
    (_previous, "a"),
    (_tree, "a, parent"),
    (_border, "a"),
    (_distance, "n, edges, s"),
    (_rank, "a"),
    (_component, "a, edges"),
)


def _weighted(back):
    side = "右" if back else "左"
    order = "逆序" if back else "原序"
    x = "reversed(b)" if back else "b"
    return _Stage(
        "weight_right" if back else "weight_left",
        (
            f"把b从{side}向另一端依次标号1,2,3,…，返回每项乘其标号后的总和。",
            f"求b的加权和，权数是该项从{side}边数起的位置，起始位置为1。",
            f"将b按{order}读出，第一个数乘1，第二个乘2，以此类推。返回所有乘积之和。",
        ),
        f"""
        return sum(i * x for i, x in enumerate({x}, 1))
        """,
    )


def _extreme(high):
    comp, fn = ("大", "max") if high else ("小", "min")
    return _Stage(
        "adjacent_max" if high else "adjacent_min",
        (
            f"返回列表，首项照抄b的首项，其余位置i填入b[i-1]与b[i]的最{comp}值。",
            f"从左向右扫描b，读入第一项时直接报出该项，以后每次报当前项与前一项中的较{comp}值。按报告次序返回列表。",
            f"返回与b等长的数组，位置i存放b[max(0,i-1):i+1]中的最{comp}值。",
        ),
        f"""
        ans = b[:1]
        for i in range(1, len(b)):
            ans.append({fn}(b[i - 1], b[i]))
        return ans
        """,
    )


def _pair(square):
    metric, formula = ("差的平方", "(b[i]-b[j])**2") if square else ("绝对差", "abs(b[i]-b[j])")
    body = (
        """
        return len(b) * sum(x * x for x in b) - sum(b) ** 2
        """
        if square
        else """
        b.sort()
        return sum((2 * i + 1 - len(b)) * x for i, x in enumerate(b))
        """
    )
    return _Stage(
        "pairs_square" if square else "pairs_abs",
        (
            f"返回b中所有下标对i<j对应两数的{metric}之和。",
            f"求b中两两元素的{metric}的总和。每对不同位置只取一次，即使值相同也按位置区分。",
            f"对0<=i<j<len(b)，累加{formula}，返回总数。",
        ),
        body,
    )


def _run(fall):
    order, rel, op = ("递减", "小", "<") if fall else ("递增", "大", ">")
    return _Stage(
        "falling" if fall else "rising",
        (
            f"返回b中最长严格{order}连续段的元素个数。",
            f"从b中截一段连续的数，要求每一项都比前一项{rel}，最多能截多少项？",
            f"求b的最长严格{order}子数组长度，不允许跳过中间元素，单个元素也算一段。",
        ),
        f"""
        ans = d = 0
        for i, x in enumerate(b):
            if i and x {op} b[i - 1]:
                d += 1
            else:
                d = 1
            ans = max(ans, d)
        return ans
        """,
    )


def _singletons(suffix):
    part, data, stop, finish = (
        ("后缀", "b[i:]", "最后一项", "ans[::-1]") if suffix else ("前缀", "b[:i+1]", "第一项", "ans")
    )
    order = "从长到短" if suffix else "从短到长"
    stream = "reversed(b)" if suffix else "b"
    return _Stage(
        "singletons_suffix" if suffix else "singletons_prefix",
        (
            f"对b的每个非空{part}，数出其中恰好出现一次的数值有多少个。返回按{part}长度{order}排列的计数列表。",
            f"求b中每一项与{stop}之间含两端的区间有多少种数值只出现过一次，按该项在b中的原顺序返回列表。",
            f"输出与b等长的列表，位置i记录{data}中出现次数等于1的数值个数。",
        ),
        f"""
        count = {{}}
        s = 0
        ans = []
        for x in {stream}:
            count[x] = count.get(x, 0) + 1
            if count[x] == 1:
                s += 1
            elif count[x] == 2:
                s -= 1
            ans.append(s)
        return {finish}
        """,
    )


def _parity(odd):
    kind, target, index = ("奇", "1", "1 - s") if odd else ("偶", "0", "s")
    return _Stage(
        "odd_ranges" if odd else "even_ranges",
        (
            f"返回b中元素之和为{kind}数的非空连续子数组个数。",
            f"求在b中选取一个非空连续区间的方案数，要求所选各项相加得到{kind}数，端点不同就算不同方案。",
            f"有多少对下标0<=l<=r<len(b)使得sum(b[l:r+1])除以2的余数为{target}？返回数量。",
        ),
        f"""
        count = [1, 0]
        ans = s = 0
        for x in b:
            s = (s + x) % 2
            ans += count[{index}]
            count[s] += 1
        return ans
        """,
    )


_SECOND = (_weighted, _extreme, _pair, _run, _singletons, _parity)


def _questions(signature, first, second):
    empty = (
        "b为空时返回空列表。"
        if second.name.startswith(("adjacent_", "singletons_"))
        else "b为空时返回0。"
    )
    scale = "输入总规模N不超过10万，时间O(N log N)或更快。"
    a, b, c = first.descriptions
    x, y, z = second.descriptions
    return (
        f"用Python实现{signature}。{a}{x}{empty}{scale}",
        f"{y}这里b由以下规则确定。{b}{empty}请写出函数{signature}。{scale}",
        f"{c}{z}{empty}{scale}只给出Python代码，入口为{signature}。",
    )


def _source(signature, first, second):
    body = "\n".join(dedent(stage.body).strip() for stage in (first, second))
    return f"def {signature}:\n" + indent(body, "    ")


_ARRAYS = (
    [],
    [-3],
    [2, 2, 2, 2],
    [5, -1, 5, -1, 5],
    [0, 1, 2, 3, 4, 5],
    [4, 3, 1, 0, -2, -9],
    [-7, 2, 2, -7, 2, 2, -7],
    [1, 1, 0, 1, 1, 0, 1, 1],
    [8, 1, 9, -1, 3, 4, -5, 3, 4],
    [0, -3, -3, -2, 2, -1, 0],
    [2, 1, 2, 3, 2, 1, 2],
    [3, 2, 1, 3],
)


def _inputs(factory):
    if factory is _window:
        for a, k in zip(_ARRAYS, (2, 1, 3, 2, 6, 1, 8, 3, 3, 2, 4, 2), strict=True):
            yield [a, k]
    elif factory is _tree:
        for i, a in enumerate(([4, -2, -3], *_ARRAYS[1:])):
            # Include stars, chains, binary trees and non-uniform branches.
            parent = [-1] + [(0, j - 1, (j - 1) // 2, 5 % j)[i % 4] for j in range(1, len(a))]
            yield [a, parent]
    elif factory in (_distance, _component):
        graphs = (
            (1, [], 0),
            (1, [[0, 0]], 0),
            (3, [[1, 2]], 0),
            (2, [[0, 1], [0, 1], [1, 0]], 1),
            (4, [[0, 1], [1, 2], [2, 3]], 0),
            (5, [[1, 3], [4, 1], [0, 2], [3, 4], [3, 2]], 3),
            (5, [[4, 3], [3, 2], [2, 1], [1, 0], [3, 0]], 0),
            (6, [[1, 1], [0, 1], [2, 3], [4, 5], [3, 0], [5, 3]], 2),
            (4, [[2, 0], [2, 1], [3, 2], [0, 3], [2, 3]], 1),
            (7, [[2, 1], [5, 0], [6, 5], [0, 4], [6, 4], [4, 2], [2, 3]], 5),
            (6, [[3, 4], [2, 4], [3, 5], [5, 2], [3, 1], [4, 0], [0, 1]], 4),
            (8, [[0, 3], [6, 4], [4, 3], [5, 2], [1, 5], [1, 3], [7, 1], [7, 6]], 6),
        )
        for i, (n, edges, s) in enumerate(graphs):
            if factory is _distance:
                yield [n, edges, s]
            else:
                yield [[(5 * j + 3 * i) % 11 - 5 for j in range(n)], edges]
    else:
        for a in _ARRAYS:
            yield [a]


def _first_reference(factory, variant, args):
    a = args[0]
    if factory is _window:
        k = args[1]
        pick = min if variant else max
        return [pick(a[j - k : j]) for j in range(k, len(a) + 1)]
    if factory is _subsequence:
        # Enumerate subsequences, tracking the final position of each one.
        lengths = [0] * len(a)
        for k in range(1, len(a) + 1):
            for chosen in combinations(range(len(a)), k):
                if all((a[i] <= a[j] if variant else a[i] < a[j]) for i, j in zip(chosen, chosen[1:])):
                    lengths[chosen[-1]] = k
        return lengths
    if factory is _previous:
        out = []
        for i, x in enumerate(a):
            hits = [j for j, y in enumerate(a[:i]) if (y < x if variant else y > x)]
            out.append(i - max(hits) if hits else 0)
        return out
    if factory is _tree:
        parent = args[1]
        out = [0] * len(a)
        for i, x in enumerate(a):
            while i >= 0:
                out[i] += x if not variant or x > 0 else 0
                i = parent[i]
        return out
    if factory is _border:
        out = []
        for i in range(len(a)):
            t = a[i:] if variant else a[: i + 1]
            out.append(max(j for j in range(len(t)) if t[:j] == t[len(t) - j :]))
        return out
    if factory is _distance:
        # All-pairs distances, with n as infinity.
        n, edges, s = args
        dist = [[0 if i == j else n for j in range(n)] for i in range(n)]
        for u, v in edges:
            dist[u][v] = min(dist[u][v], 1)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
        out = [row[s] for row in dist] if variant else dist[s]
        return [-1 if x == n else x for x in out]
    if factory is _rank:
        return [sum((y > x if variant else y < x) for y in a[:i]) for i, x in enumerate(a)]
    if factory is _component:
        edges = args[1]
        out = []
        for i, (u, _) in enumerate(edges):
            nodes = {u}
            for _ in range(len(a)):
                for x, y in edges[: i + 1]:
                    if x in nodes or y in nodes:
                        nodes.update((x, y))
            out.append(sum(a[j] for j in nodes) if variant else len(nodes))
        return out
    raise ValueError("unknown first stage")


def _second_reference(factory, variant, b):
    n = len(b)
    if factory is _weighted:
        return sum(sum(b[: i + 1] if variant else b[i:]) for i in range(n))
    if factory is _extreme:
        return [sorted(b[max(0, i - 1) : i + 1], reverse=variant)[0] for i in range(n)]
    if factory is _pair:
        return sum(abs(x - y) ** (2 if variant else 1) for x, y in combinations(b, 2))
    if factory is _run:
        longest = 0
        for i in range(n):
            for j in range(i + 1, n + 1):
                if sorted(set(b[i:j]), reverse=variant) == b[i:j]:
                    longest = max(longest, j - i)
        return longest
    if factory is _singletons:
        parts = (b[i:] if variant else b[: i + 1] for i in range(n))
        return [sum(part.count(x) == 1 for x in part) for part in parts]
    if factory is _parity:
        return sum(sum(b[i:j]) % 2 == variant for i, j in combinations(range(n + 1), 2))
    raise ValueError("unknown second stage")


def examples():
    """Yield paired training and held-out tasks. Inspect heldout before ingestion."""
    for f, (build_first, params) in enumerate(_FIRST):
        family = build_first.__name__.lstrip("_")
        signature = f"solve({params})"
        for v in (False, True):
            first = build_first(v)
            rows = [(args, _first_reference(build_first, v, args)) for args in _inputs(build_first)]
            for p, build_second in enumerate(_SECOND):
                for w in (False, True):
                    second = build_second(w)
                    # Hold out one side of three pairs per family. Every operation
                    # is held out in two families and trained in the other six.
                    heldout = f % 2 == p % 2 and w == (f // 2 + p // 2) % 2
                    yield PairedProgram(
                        family=family,
                        first=first.name,
                        second=second.name,
                        questions=_questions(signature, first, second),
                        source=_source(signature, first, second),
                        heldout=heldout,
                        cases=tuple(
                            (deepcopy(args), _second_reference(build_second, w, b)) for args, b in rows
                        ),
                    )
