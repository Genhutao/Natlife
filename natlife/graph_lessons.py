"""Compositional Chinese graph lessons with independent small-instance oracles.

Every family varies three binary rules and an output. Each rule triple loses
one output to the holdout, including all four descriptions of that task.
"""

from functools import lru_cache
from itertools import combinations, product
from random import Random

_VERTEX_RESULTS = {
    "count": "len(hit)",
    "nodes": "hit",
    "sum": "sum(d[u] for u in hit)",
    "scores": "[d[u] for u in hit]",
    "best": "max(hit, key=lambda u: d[u], default=-1)",
}


def _vertex_goal(output, metric="得分"):
    return {
        "count": "返回达标点数。",
        "nodes": "返回达标点编号的升序列表。",
        "sum": f"返回所有达标点的{metric}之和。",
        "scores": f"按点号升序返回达标点的{metric}列表。",
        "best": f"返回达标点中{metric}最大者的编号，并列取最小编号，无则返回-1。",
    }[output]


def _vertex_answer(output, pairs):
    if output == "count":
        return len(pairs)
    if output == "nodes":
        return [u for u, _ in pairs]
    if output == "sum":
        return sum(score for _, score in pairs)
    if output == "scores":
        return [score for _, score in pairs]
    return min(pairs, key=lambda pair: (-pair[1], pair[0]))[0] if pairs else -1


def _route_questions(both, peak, entry, output):
    head = "给非负点费a、边表edges=[(u,v,w),…]（w>0）、起点s和预算k≥0。点号0至len(a)-1。"
    direction = "边可双向走" if both else "边只可从u到v"
    cost = "w加该步终点的点费" if entry else "w加该步起点的点费"
    measure = "最大单步代价" if peak else "各步代价之和"
    goal = _vertex_goal(output, "距离")
    tail = f"除s外可达且距离≤k的点达标。{goal}点边各≤10万。"
    return (
        f"{head}{direction}，每步代价为{cost}。从s到某点的路径中，{measure}的最小值为距离。{tail}",
        f"{head}{direction}。每走一步付{cost}。从s出发，按{measure}计价，最低路径价即距离。{tail}",
        f"{head}求s到各点的距离。{direction}，单步花费是{cost}。路径要使{measure}最小，此值即距离。{tail}",
        f"{head}以s为源，{direction}。一步收{cost}，整条路线按{measure}收费。距离取最便宜路线的费用。{tail}",
    )


def _route_code(both, peak, entry, output):
    reverse = "        g[v].append((u, w))\n" if both else ""
    fee = "a[v]" if entry else "a[u]"
    update = "max(x, cost)" if peak else "x + cost"
    return f"""def solve(a, edges, s, k):
    from heapq import heappop, heappush
    n = len(a)
    g = [[] for _ in a]
    for u, v, w in edges:
        g[u].append((v, w))
{reverse}    d = [None] * n
    d[s] = 0
    q = [(0, s)]
    while q:
        x, u = heappop(q)
        if x != d[u]:
            continue
        for v, w in g[u]:
            cost = w + {fee}
            y = {update}
            if y <= k and (d[v] is None or y < d[v]):
                d[v] = y
                heappush(q, (y, v))
    hit = [u for u in range(n) if u != s and d[u] is not None]
    return {_VERTEX_RESULTS[output]}
"""


def _route_answer(spec, a, edges, s, k):
    # Enumerate simple paths. Nonnegative charges make cycles unnecessary.
    both, peak, entry, output = spec
    options = [[] for _ in a]

    def walk(path, costs):
        u = path[-1]
        if costs:
            options[u].append(max(costs) if peak else sum(costs))
        for i, j, w in edges:
            if i == u:
                v = j
            elif both and j == u:
                v = i
            else:
                continue
            if v not in path:
                walk(path + [v], costs + [w + a[v if entry else u]])

    walk([s], [])
    pairs = [(u, min(xs)) for u, xs in enumerate(options) if xs and min(xs) <= k]
    return _vertex_answer(output, pairs)


def _schedule_questions(back, minimize, free, output):
    head = "给整数点权a、边表edges=[(u,v,w),…]（w为整数边权）和整数k。点号0至len(a)-1。"
    direction = "v指向u" if back else "u指向v"
    start = "可从任意点出发" if free else "只能从入度为0的点出发"
    opt = "最小" if minimize else "最大"
    tail = f"含零步路径。得分≥k的点达标。{_vertex_goal(output)}有环则返回None。线性时间。"
    return (
        f"{head}{direction}，{start}。路径权为沿途点权与边权之和。各点得分取以它结束的路径权{opt}值。{tail}",
        f"{head}边按{direction}。{start}。对每个终点，求路径上所有点和边的权重和的{opt}值作得分。{tail}",
        f"{head}沿有向边走，{direction}，{start}。起步计起点权，每步累加边权和到达点权。终点得分取累计值的{opt}值。{tail}",
        f"{head}约定{direction}。路径{start}，总分含首尾在内的全部点权及经过的边权。每点得分为到此的{opt}总分。{tail}",
    )


def _schedule_code(back, minimize, free, output):
    order = "v, u" if back else "u, v"
    initial = "a[:]" if free else "[a[u] if deg[u] == 0 else None for u in range(n)]"
    cmp = "<" if minimize else ">"
    return f"""def solve(a, edges, k):
    n = len(a)
    g = [[] for _ in a]
    deg = [0] * n
    for {order}, w in edges:
        g[u].append((v, w))
        deg[v] += 1
    d = {initial}
    q = [u for u in range(n) if deg[u] == 0]
    seen = 0
    while q:
        u = q.pop()
        seen += 1
        for v, w in g[u]:
            x = d[u] + w + a[v]
            if d[v] is None or x {cmp} d[v]:
                d[v] = x
            deg[v] -= 1
            if deg[v] == 0:
                q.append(v)
    if seen != n:
        return None
    hit = [u for u in range(n) if d[u] >= k]
    return {_VERTEX_RESULTS[output]}
"""


def _schedule_answer(spec, a, edges, k):
    back, minimize, free, output = spec
    arcs = [(v, u, w) if back else (u, v, w) for u, v, w in edges]
    targets = {v for _, v, _ in arcs}
    scores = [[] for _ in a]
    # Start everywhere, including inside components without sources, to
    # discover cycles even when paths there cannot contribute a score.
    paths = [([u], 0) for u in range(len(a))]
    while paths:
        path, edge_sum = paths.pop()
        if free or path[0] not in targets:
            scores[path[-1]].append(edge_sum + sum(a[i] for i in path))
        for u, v, w in arcs:
            if u == path[-1]:
                if v in path:
                    return None
                paths.append((path + [v], edge_sum + w))
    opt = min if minimize else max
    pairs = [(u, opt(xs)) for u, xs in enumerate(scores) if opt(xs) >= k]
    return _vertex_answer(output, pairs)


_SPANNING_GOALS = {
    "cost": "返回树的总费用。",
    "time": "返回树的总耗时。",
    "both": "返回列表[树的总费用,树的总耗时]。",
    "edges": "返回选中边的下标升序列表。",
    "degree": "按点号升序返回树中各点的度数列表。",
}


def _spanning_questions(by_time, maximize, lower, output):
    head = "给点数n≥1、无向边表edges=[(u,v,费用,耗时),…]和整数k。点号和原始边下标从0起。"
    main, other = ("耗时", "费用") if by_time else ("费用", "耗时")
    cmp = "不小于" if lower else "不大于"
    opt = "最大" if maximize else "最小"
    tail = f"并列取升序边下标序列字典序最小的树。{_SPANNING_GOALS[output]}无解返回-1。点边各≤10万。"
    return (
        f"{head}只用{other}{cmp}k的边，求总{main}{opt}的生成树。{tail}",
        f"{head}用n-1条边连通所有点。每条边的{other}须{cmp}k，要求所用边的{main}之和{opt}。{tail}",
        f"{head}删去不满足“{other}{cmp}k”的边，剩余图中找一棵{main}总和{opt}的生成树。{tail}",
        f"{head}用无环边集连通全部点。单边{other}{cmp}k才可选。目标是让总{main}{opt}。{tail}",
    )


def _spanning_code(by_time, maximize, lower, output):
    main, other = ("t", "c") if by_time else ("c", "t")
    key = "-" + main if maximize else main
    cmp = ">=" if lower else "<="
    result = {
        "cost": "    return sum(edges[i][2] for i in chosen)",
        "time": "    return sum(edges[i][3] for i in chosen)",
        "both": "    return [sum(edges[i][j] for i in chosen) for j in (2, 3)]",
        "edges": "    return sorted(chosen)",
        "degree": """    degree = [0] * n
    for i in chosen:
        u, v, c, t = edges[i]
        degree[u] += 1
        degree[v] += 1
    return degree""",
    }[output]
    return f"""def solve(n, edges, k):
    p = [-1] * n
    def root(u):
        while p[u] >= 0:
            u = p[u]
        return u
    pool = [({key}, i) for i, (u, v, c, t) in enumerate(edges) if {other} {cmp} k]
    chosen = []
    for _, i in sorted(pool):
        u, v, c, t = edges[i]
        x, y = root(u), root(v)
        if x == y:
            continue
        if p[x] > p[y]:
            x, y = y, x
        p[x] += p[y]
        p[y] = x
        chosen.append(i)
    if len(chosen) != n - 1:
        return -1
{result}
"""


def _spanning_answer(spec, n, edges, k):
    # Among all connected n-1 edge subsets optimize the total, then the
    # entire sorted index tuple. This checks Kruskal's tie rule independently.
    by_time, maximize, lower, output = spec
    main, other = (3, 2) if by_time else (2, 3)
    allowed = [i for i, e in enumerate(edges) if (e[other] >= k if lower else e[other] <= k)]
    best = None
    for ids in combinations(allowed, n - 1):
        reached = {0}
        for _ in range(n - 1):
            for i in ids:
                u, v = edges[i][:2]
                if u in reached or v in reached:
                    reached.update((u, v))
        if len(reached) == n:
            total = sum(edges[i][main] for i in ids)
            candidate = (-total if maximize else total, ids)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return -1
    ids = best[1]
    cost, time = (sum(edges[i][j] for i in ids) for j in (2, 3))
    if output == "edges":
        return list(ids)
    if output == "degree":
        return [sum(v in edges[i][:2] for i in ids) for v in range(n)]
    return {"cost": cost, "time": time, "both": [cost, time]}[output]


def _tree_questions(cover, minimize, include, output):
    head = "给整数点权a、无向树边edges=[(u,v),…]和整数k。点号0至len(a)-1，整树以0为根。"
    force = "必选" if include else "禁选"
    rule = "每条内部边至少选一端" if cover else "每条内部边至多选一端"
    opt = "最小" if minimize else "最大"
    tail = f"空集权和为0。得分≥k的点达标。{_vertex_goal(output)}线性时间。"
    return (
        f"{head}在每棵子树中独立选点，{force}子树根，{rule}。子树根得分是所选点权和的{opt}值。{tail}",
        f"{head}对每个点x，只在x和它的全部后代中选点。{force}x，{rule}。以选中点的{opt}权值总和为x的得分。{tail}",
        f"{head}每个点给自己的子树打分。子树内{rule}，且{force}该子树的根。合法选法的{opt}点权和即得分。{tail}",
        f"{head}分别考虑所有有根子树。目标是让入选点权值之和{opt}，条件为{rule}且{force}子树根。最优值记为该根得分。{tail}",
    )


def _tree_code(cover, minimize, include, output):
    opt = "min" if minimize else "max"
    either = f"{opt}(take[v], skip[v])"
    take, skip = (either, "take[v]") if cover else ("skip[v]", either)
    scores = "take" if include else "skip"
    return f"""def solve(a, edges, k):
    n = len(a)
    g = [[] for _ in a]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    parent = [-1] * n
    order = [0]
    for u in order:
        for v in g[u]:
            if v != parent[u]:
                parent[v] = u
                order.append(v)
    take = a[:]
    skip = [0] * n
    for v in reversed(order[1:]):
        u = parent[v]
        take[u] += {take}
        skip[u] += {skip}
    d = {scores}
    hit = [u for u in range(n) if d[u] >= k]
    return {_VERTEX_RESULTS[output]}
"""


def _tree_answer(spec, a, edges, k):
    # Recover descendants by path membership, then exhaust all vertex sets.
    cover, minimize, include, output = spec
    paths = {0: {0}}
    while len(paths) < len(a):
        for u, v in edges:
            if u in paths and v not in paths:
                paths[v] = paths[u] | {v}
            elif v in paths and u not in paths:
                paths[u] = paths[v] | {u}
    pairs = []
    for root in range(len(a)):
        sub = {v for v, path in paths.items() if root in path}
        inner = [(u, v) for u, v in edges if u in sub and v in sub]
        rest = list(sub - {root})
        options = []
        for mask in range(1 << len(rest)):
            chosen = {v for i, v in enumerate(rest) if mask & (1 << i)}
            if include:
                chosen.add(root)
            if cover:
                valid = all(u in chosen or v in chosen for u, v in inner)
            else:
                valid = all(u not in chosen or v not in chosen for u, v in inner)
            if valid:
                options.append(sum(a[v] for v in chosen))
        score = min(options) if minimize else max(options)
        if score >= k:
            pairs.append((root, score))
    return _vertex_answer(output, pairs)


_SPREAD_GOALS = {
    "count": "返回达标格数。",
    "sum": "返回达标格的距离之和。",
    "peak": "返回达标格的最大距离，无则返回-1。",
    "cells": "按行再按列升序返回达标格的[行,列]列表，坐标从0起。",
    "best": "返回达标格中距离最大者的[行,列]，并列取字典序最小者，无则返回[]，坐标从0起。",
}


def _spread_questions(source2, diagonal, passable, output):
    source, other = (2, 1) if source2 else (1, 2)
    moves = "可走八邻格，允许斜穿墙角" if diagonal else "只可上下左右走一格"
    access = "可经过" if passable else "不可走"
    head = f"给非空矩形grid和整数k≥0。-1为墙，0为空地，{source}为源，{other}{access}。每步{moves}。"
    tail = f"{_SPREAD_GOALS[output]}时间与格数成正比。"
    return (
        f"{head}空地的距离是到最近源所需的最少步数。可达且距离≤k的空地达标。{tail}",
        f"{head}所有源同时扩散，每轮走一步。空地首次被触及的轮数为距离，前k轮被触及的空地达标。{tail}",
        f"{head}从任意源出发，至多走k步能抵达的空地达标。距离取从最近源到该格的最少步数。{tail}",
        f"{head}每块空地寻找最近的源，距离按最少移动次数算。仅距离不超过k且能找到源的空地达标。{tail}",
    )


def _spread_code(source2, diagonal, passable, output):
    source = 2 if source2 else 1
    steps = "(1, 0), (-1, 0), (0, 1), (0, -1)"
    if diagonal:
        steps += ", (1, 1), (1, -1), (-1, 1), (-1, -1)"
    # Sources are already visited, so empty cells suffice in the blocking case.
    open_cell = "grid[x][y] != -1" if passable else "grid[x][y] == 0"
    result = {
        "count": "len(hit)",
        "sum": "sum(d[i][j] for i, j in hit)",
        "peak": "max((d[i][j] for i, j in hit), default=-1)",
        "cells": "hit",
        "best": "max(hit, key=lambda p: d[p[0]][p[1]], default=[])",
    }[output]
    return f"""def solve(grid, k):
    from collections import deque
    n, m = len(grid), len(grid[0])
    d = [[-1] * m for _ in grid]
    q = deque()
    for i in range(n):
        for j in range(m):
            if grid[i][j] == {source}:
                d[i][j] = 0
                q.append((i, j))
    while q:
        i, j = q.popleft()
        if d[i][j] == k:
            continue
        for a, b in ({steps}):
            x, y = i + a, j + b
            if 0 <= x < n and 0 <= y < m and d[x][y] < 0 and {open_cell}:
                d[x][y] = d[i][j] + 1
                q.append((x, y))
    hit = [[i, j] for i, row in enumerate(grid) for j, v in enumerate(row) if v == 0 and d[i][j] >= 0]
    return {result}
"""


def _spread_answer(spec, grid, k):
    # Recompute each round from the previous reached set by pairwise distance.
    source2, diagonal, passable, output = spec
    cells = {(i, j): v for i, row in enumerate(grid) for j, v in enumerate(row)}
    source = 2 if source2 else 1
    reached = {p for p in cells if cells[p] == source}
    unseen = {p for p in cells if cells[p] == 0 or (passable and cells[p] == 3 - source)}
    distances = {}
    for r in range(1, k + 1):
        wave = set()
        for i, j in unseen:
            for x, y in reached:
                dx, dy = abs(x - i), abs(y - j)
                if (max(dx, dy) if diagonal else dx + dy) == 1:
                    wave.add((i, j))
                    break
        if not wave:
            break
        reached.update(wave)
        unseen.difference_update(wave)
        distances.update({p: r for p in wave if cells[p] == 0})
    if output == "count":
        return len(distances)
    if output == "sum":
        return sum(distances.values())
    if output == "peak":
        return max(distances.values(), default=-1)
    if output == "cells":
        return [list(p) for p in sorted(distances)]
    if not distances:
        return []
    return list(min(distances, key=lambda p: (-distances[p], p)))


def _route_cases(rng):
    yield [[0], [], 0, 0]
    yield [[3, 0, 1], [[0, 1, 2], [2, 1, 1]], 0, 5]
    yield [[3, 1, 2], [[0, 1, 7], [0, 1, 1], [1, 2, 4], [0, 2, 7]], 0, 9]
    yield [[0, 0, 0, 0], [[2, 1, 2], [2, 0, 2], [0, 1, 1], [3, 2, 1]], 2, 2]
    yield [[7, 1, 4, 0], [[0, 1, 2], [1, 2, 1], [2, 0, 7], [3, 2, 2]], 1, 8]
    yield [[2, 0, 1, 1], [[2, 2, 1], [1, 0, 1], [0, 2, 1]], 2, 6]
    yield [[2, 1, 7, 2, 0], [[2, 0, 4], [2, 1, 3], [1, 0, 1], [4, 1, 2]], 2, 15]
    yield [[1, 2, 3], [[0, 2, 3], [1, 0, 2]], 0, 0]
    yield [[0, 0, 0], [[0, 1, 2], [1, 2, 3]], 0, 3]
    yield [[0, 7], [[0, 1, 1]], 0, 2]
    for _ in range(16):
        n = rng.randint(2, 7)
        a = [rng.randrange(7) for _ in range(n)]
        edges = [[*rng.sample(range(n), 2), rng.randint(1, 8)] for _ in range(rng.randint(n, n + 5))]
        yield [a, edges, rng.randrange(n), rng.randint(2, 18)]


def _schedule_cases(rng):
    yield [[-3], [], -3]
    yield [[1, 2], [[1, 1, 3]], 1]
    yield [[3, 0, 2, 1], [[0, 1, 1], [2, 3, 1], [3, 2, -1]], 2]
    yield [[5, 5, 1], [], 5]
    yield [[4, -8, 6], [[2, 1, -3], [1, 0, 1], [2, 0, -4]], 2]
    yield [[-3, -5, -2, -1], [[0, 1, 2], [1, 3, 2], [0, 3, 7]], -6]
    yield [[3, -1, 2, -5], [[1, 3, 2], [0, 2, -5], [1, 2, 1], [0, 2, 2]], 0]
    yield [[-2, 8, 4, -2], [[0, 1, 1], [0, 2, 5], [1, 3, -4], [2, 3, 2]], 4]
    yield [[-5, 8], [[0, 1, -6]], 3]
    yield [[7, 1], [[0, 1, 8]], 10]
    for i in range(16):
        n = rng.randint(3, 7)
        a = [rng.randint(-7, 7) for _ in range(n)]
        order = rng.sample(range(n), n)
        edges = [[u, v, rng.randint(-6, 6)] for u, v in combinations(order, 2) if rng.random() < 0.5]
        if i % 6 == 0:
            u, v = order[:2]
            edges.extend([[u, v, 0], [v, u, -1]])
        rng.shuffle(edges)
        yield [a, edges, rng.randint(-7, 6)]


def _spanning_cases(rng):
    yield [1, [], 0]
    yield [3, [[0, 2, 1, 3], [0, 0, 2, 2]], 2]
    yield [2, [[0, 1, 4, 2], [1, 0, 2, 4], [0, 1, 3, 3]], 3]
    yield [3, [[2, 1, 2, 2], [0, 2, 2, 2], [0, 1, 2, 2]], 2]
    yield [3, [[0, 1, 3, 2], [0, 2, 3, 1], [1, 2, 3, 3], [0, 0, 9, 9]], 3]
    yield [3, [[0, 2, 6, 3], [1, 2, 4, 3], [0, 1, 5, 3], [1, 1, 1, 1]], 3]
    yield [4, [[0, 1, 2, 4], [1, 2, 5, 3], [2, 3, 4, 1], [0, 3, 2, 2], [1, 3, 1, 3]], 3]
    yield [4, [[1, 0, 3, 2], [1, 2, 1, 4], [3, 1, 3, 4], [2, 0, 4, 4], [0, 3, 4, 2]], 3]
    yield [2, [[0, 1, 0, 0], [1, 0, 0, 1], [0, 1, 1, 0]], 0]
    yield [3, [[0, 1, 4, 1], [0, 2, 2, 9], [1, 2, 7, 2]], 3]
    for _ in range(16):
        n = rng.randint(2, 6)
        pairs = [(v, rng.randrange(v)) for v in range(1, n)]
        pairs.extend(rng.sample(range(n), 2) for _ in range(5))
        rng.shuffle(pairs)
        edges = [[u, v, rng.randint(1, 5), rng.randint(1, 5)] for u, v in pairs]
        yield [n, edges, rng.randint(2, 4)]


def _tree_cases(rng):
    yield [[-2], [], 0]
    yield [[0], [], 0]
    yield [[3, 3], [[1, 0]], 3]
    yield [[-1, -3, -2, -4], [[1, 0], [1, 2], [2, 3]], -4]
    yield [[0, 5, -5, 5, 1], [[0, 1], [2, 0], [3, 0], [0, 4]], 0]
    yield [[5, 2, 4, 0, -6], [[2, 1], [1, 3], [3, 4], [3, 0]], 3]
    yield [[-3, 9, 4, -2, -6, 1], [[4, 5], [3, 4], [3, 0], [1, 0], [1, 2]], -7]
    yield [[3, 2, 1, 9, 4], [[0, 1], [2, 1], [3, 2], [3, 4]], 5]
    yield [[1, 1, 1, 1], [[1, 0], [2, 0], [3, 0]], 1]
    yield [[4, 3, 5, 2, 1, 0, 6], [[1, 4], [0, 1], [2, 6], [1, 3], [0, 2], [2, 5]], 0]
    for _ in range(16):
        n = rng.randint(3, 9)
        a = [rng.randint(-8, 8) for _ in range(n)]
        order = rng.sample(range(n), n)
        edges = [[order[i], order[rng.randrange(i)]] for i in range(1, n)]
        rng.shuffle(edges)
        yield [a, edges, rng.randint(-8, 7)]


def _spread_cases(rng):
    yield [[[0]], 4]
    yield [[[1, 2]], 1]
    yield [[[0, 1, 0, 2, 0]], 0]
    yield [[[1, 2, 0, 0, 0]], 4]
    yield [[[2], [1], [0], [0], [0]], 3]
    yield [[[1, -1, 2], [-1, 0, -1], [0, 0, 0]], 2]
    yield [[[1, 0, 0, 2], [0, -1, -1, 0], [2, 0, 0, 1]], 4]
    yield [[[0, -1, 1, 0], [-1, -1, -1, 0], [2, 0, 0, 0]], 6]
    yield [[[-1, -1], [-1, -1]], 1]
    yield [[[2, 0, -1, 1, 0], [0, 0, -1, 0, 0], [0, 0, -1, 0, 0]], 5]
    for _ in range(16):
        n, m = rng.randint(2, 5), rng.randint(2, 6)
        grid = [rng.choices((-1, 0, 1, 2), weights=(2, 5, 1, 1), k=m) for _ in range(n)]
        yield [grid, rng.randint(1, n + m)]


_FAMILIES = {
    "graph_route": (_route_questions, _route_code, _route_cases, _route_answer, _VERTEX_RESULTS),
    "graph_schedule": (
        _schedule_questions,
        _schedule_code,
        _schedule_cases,
        _schedule_answer,
        _VERTEX_RESULTS,
    ),
    "graph_spanning": (
        _spanning_questions,
        _spanning_code,
        _spanning_cases,
        _spanning_answer,
        _SPANNING_GOALS,
    ),
    "graph_tree": (_tree_questions, _tree_code, _tree_cases, _tree_answer, _VERTEX_RESULTS),
    "graph_spread": (_spread_questions, _spread_code, _spread_cases, _spread_answer, _SPREAD_GOALS),
}


def _specs():
    for offset, (family, parts) in enumerate(_FAMILIES.items()):
        for row, rules in enumerate(product((False, True), repeat=3)):
            for column, output in enumerate(parts[-1]):
                yield family, (*rules, output), column == (row + offset) % 5


def samples(heldout=False):
    """Yield four (Chinese question, Python solution, family) rows per task."""
    for family, spec, held in _specs():
        if held == heldout:
            questions, code, *_ = _FAMILIES[family]
            program = code(*spec)
            for question in questions(*spec):
                yield question, program, family


@lru_cache(maxsize=1)
def _catalog():
    return {_FAMILIES[family][1](*spec): (family, spec) for family, spec, _ in _specs()}


def examples(program, seed=412):
    """Look up a course solution exactly. No submitted code is evaluated."""
    try:
        family, spec = _catalog()[program]
    except KeyError:
        raise ValueError("unknown graph lesson solution") from None
    _, _, cases, oracle, _ = _FAMILIES[family]
    return [(args, oracle(spec, *args)) for args in cases(Random(seed))]
