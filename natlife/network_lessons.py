"""Small, independently checkable lessons on networks and grid paths.

Each specification pairs one program with four descriptions. Example generation
uses small reference problems, never the program text as executable input.
"""

from itertools import combinations, permutations
from random import Random
from textwrap import dedent, indent
from typing import NamedTuple


class _Lesson(NamedTuple):
    family: str
    mode: str
    prompts: tuple[str, ...]
    source: str


def _lesson(family, mode, args, scenes, goal, *parts):
    first, second, third, fourth = scenes
    prompts = (
        f"请实现 solve({args})。{first}{goal}",
        f"{second}函数 solve 依次接收 {args}。{goal}",
        f"调用 solve({args}) 时，{third}{goal}",
        f"{fourth}{goal}请用函数 solve 完成，参数顺序为 {args}。",
    )
    body = "\n".join(dedent(part).strip() for part in parts if part)
    source = f"def solve({args}):\n" + indent(body, "    ")
    return _Lesson("network_" + family, mode, prompts, source)


_GROUPS = (
    "n 个站点编号为 0 到 n-1，n≥1。edges 中的 [u,v] 是双向线路，允许重边和自环。能互相到达的点归为一组，孤立点单独成组。",
    "点数 n 为正，编号从 0 开始。edges 的每项 [u,v] 表示无向边，可重复或自连。允许中转，把互通的点分在同一组，独立的点也算一组。",
    "n 是正整数，点的编号为 0 至 n-1。edges 里用 [u,v] 表示双向连接，可重复，u 和 v 也可相同。直接或间接相连的点算一组，没连线的点各自成组。",
    "把 n 个村庄看成编号 0 到 n-1 的点，至少有一个村庄。edges 用 [u,v] 表示双向道路，允许多条路连接同一对点，也允许环回原村。按能否往来分组，孤村也算一组。",
)


def _groups():
    merge = """
        parent = list(range(n))
        size = [1] * n
        def root(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u
        for u, v in edges:
            a, b = root(u), root(v)
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
    """
    sizes = "sizes = [size[i] for i in range(n) if parent[i] == i]"
    for mode, goal, result in [
        ("count", "返回组数。", "len(sizes)"),
        ("largest", "返回最大一组的点数。", "max(sizes)"),
        ("smallest", "返回最小一组的点数。", "min(sizes)"),
        ("isolated", "恰好只含一个点的组有多少个？返回这个数。", "sizes.count(1)"),
        ("pairs", "返回同组内两个不同点组成的无序对总数。", "sum(s * (s - 1) // 2 for s in sizes)"),
        ("apart", "返回分属不同组的无序点对数。", "sum(s * (n - s) for s in sizes) // 2"),
        ("profile", "把每组的点数从小到大排列后返回列表，重复值保留。", "sorted(sizes)"),
        ("join", "至少再加多少条任意两点之间的双向连线才能让所有点互通？返回最少条数。", "len(sizes) - 1"),
        ("redundant", "只要各组内仍然互通，最多可删去多少条原有连线？每条记录单独计数。", "len(edges) - n + len(sizes)"),
    ]:
        yield _lesson("groups", mode, "n, edges", _GROUPS, goal, merge, sizes, "return " + result)
    for mode, extra, goal, tail in [
        ("local", "", "按点的编号顺序，返回每个点所在组的点数列表。",
         "return [size[root(i)] for i in range(n)]"),
        ("labels", "", "每组以其中最小的点编号命名。按点的编号顺序返回各点的组名列表。", """
            labels = {}
            for i in range(n):
                labels.setdefault(root(i), i)
            return [labels[root(i)] for i in range(n)]
         """),
        ("same", ", x, y", "x、y 都是有效的点编号。返回布尔值，表示它们是否同组，允许两者相同。",
         "return root(x) == root(y)"),
        ("threshold", ", k", "k 为正整数。返回所有点数至少为 k 的组一共包含的点数。",
         "return sum(size[i] for i in range(n) if parent[i] == i and size[i] >= k)"),
    ]:
        yield _lesson("groups", mode, "n, edges" + extra, _GROUPS, goal, merge, tail)


def _group_examples(mode, rng):
    cases = [
        (1, []), (1, [[0, 0]]), (4, []), (2, [[1, 0], [0, 1]]),
        (5, [[0, 4], [3, 1], [1, 2]]), (4, [[2, 3], [2, 1], [1, 3], [3, 0]]),
        (6, [[3, 0], [2, 1], [5, 4]]), (5, [[0, 1], [2, 3], [2, 2]]),
    ]
    for _ in range(8):
        n = rng.randint(2, 8)
        cases.append((n, [[rng.randrange(n), rng.randrange(n)] for _ in range(rng.randint(1, 12))]))
    for i, (n, edges) in enumerate(cases):
        reach = [[u == v for v in range(n)] for u in range(n)]
        for u, v in edges:
            reach[u][v] = reach[v][u] = True
        for k in range(n):
            for row in reach:
                if row[k]:
                    for v in range(n):
                        row[v] |= reach[k][v]
        labels = [row.index(True) for row in reach]
        profile = sorted(labels.count(v) for v in set(labels))
        pairs = sum(reach[u][v] for u, v in combinations(range(n), 2))
        args = [n, edges]
        if mode == "same":
            x, y = (0, n - 1) if i < 8 else (rng.randrange(n), rng.randrange(n))
            args.extend([x, y])
            answer = reach[x][y]
        elif mode == "threshold":
            k = i % (n + 1) + 1
            args.append(k)
            answer = sum(sum(row) >= k for row in reach)
        else:
            answer = {
                "count": len(set(labels)), "profile": profile, "labels": labels,
                "largest": profile[-1], "smallest": profile[0], "local": [sum(row) for row in reach],
                "isolated": sum(sum(row) == 1 for row in reach), "pairs": pairs,
                "apart": n * (n - 1) // 2 - pairs, "join": len(profile) - 1,
                "redundant": len(edges) - sum(s - 1 for s in profile),
            }[mode]
        yield args, answer


_MATRIX = (
    "grid 是至少一行一列的矩形整数矩阵。路线从左上角到右下角，每步只向右或向下走一格，起终点也计入。",
    "矩形网格 grid 的行列数均为正，每格有一个整数。从左上走到右下，只许每步右移或下移一格，经过的格子包括两端。",
    "grid 是有至少一个格子的矩形整数矩阵。从左上格出发，逐格向右或下走到右下格。首尾都算，若重合只计一次。",
    "给你一个行、列均非空的二维整数列表 grid，各行等长。由左上角到右下角，一步可向右或向下走一格，首尾格也在路线内。",
)


def _matrix():
    shape = "h, w = len(grid), len(grid[0])"
    for mode, goal, first, update in [
        ("min", "返回沿途格子数值之和的最小值。", "v", "v + min(prev)"),
        ("max", "返回沿途格子数值之和的最大值。", "v", "v + max(prev)"),
        ("diag_min", "本题额外允许一步走到右下相邻格。返回沿途格子数值之和的最小值。", "v", "v + min(prev)"),
        ("diag_max", "本题额外允许一步走到右下相邻格。返回沿途格子数值之和的最大值。", "v", "v + max(prev)"),
        ("absolute", "每经过一格支付格内数值的绝对值。返回最低总支付额。", "abs(v)", "abs(v) + min(prev)"),
        ("floor", "每条路线的分数为沿途最小的格值。返回能取得的最高分。", "v", "min(v, max(prev))"),
        ("ceiling", "每条路线的代价取沿途最大的格值。返回所有路线中最低的代价。", "v", "max(v, min(prev))"),
    ]:
        diagonal = "if i and j:\n            prev.append(dp[i - 1][j - 1])" if mode.startswith("diag") else ""
        body = f"""
dp = [[0] * w for _ in range(h)]
for i in range(h):
    for j in range(w):
        v = grid[i][j]
        prev = []
        if i:
            prev.append(dp[i - 1][j])
        if j:
            prev.append(dp[i][j - 1])
        {diagonal}
        dp[i][j] = {update} if prev else {first}
return dp[-1][-1]
"""
        yield _lesson("matrix", mode, "grid", _MATRIX, goal, shape, body)
    for mode, select, word in [("ways_min", "min", "最小"), ("ways_max", "max", "最大")]:
        yield _lesson("matrix", mode, "grid", _MATRIX,
                      f"沿途数值之和达到{word}值的不同路线共有多少条？按经过格子的序列区分，返回条数。", shape, f"""
            score = [[0] * w for _ in range(h)]
            ways = [[0] * w for _ in range(h)]
            score[0][0] = grid[0][0]
            ways[0][0] = 1
            for i in range(h):
                for j in range(w):
                    if i == j == 0:
                        continue
                    prev = []
                    if i:
                        prev.append((score[i - 1][j], ways[i - 1][j]))
                    if j:
                        prev.append((score[i][j - 1], ways[i][j - 1]))
                    best = {select}(x for x, count in prev)
                    score[i][j] = best + grid[i][j]
                    ways[i][j] = sum(count for x, count in prev if x == best)
            return ways[-1][-1]
        """)
    yield _lesson("matrix", "cap", "grid, cap", _MATRIX,
                  "只能经过数值不大于整数 cap 的格子。返回符合条件的路线条数，无路返回 0。", shape, """
        ways = [[0] * w for _ in range(h)]
        ways[0][0] = 1
        for i in range(h):
            for j in range(w):
                if grid[i][j] > cap:
                    ways[i][j] = 0
                    continue
                if i:
                    ways[i][j] += ways[i - 1][j]
                if j:
                    ways[i][j] += ways[i][j - 1]
        return ways[-1][-1]
    """)
    yield _lesson("matrix", "strict", "grid", _MATRIX,
                  "要求每走一步，新格的数值都严格大于上一格的数值。返回合格路线数，只有一格时算一条。", shape, """
        ways = [[0] * w for _ in range(h)]
        ways[0][0] = 1
        for i in range(h):
            for j in range(w):
                if i and grid[i][j] > grid[i - 1][j]:
                    ways[i][j] += ways[i - 1][j]
                if j and grid[i][j] > grid[i][j - 1]:
                    ways[i][j] += ways[i][j - 1]
        return ways[-1][-1]
    """)
    yield _lesson("matrix", "energy", "grid", _MATRIX,
                  "进每格时把格值加到能量上。出发前及进入每格后能量都须为正整数，返回能走完全程的最小初始能量。", shape, """
        need = [[0] * w for _ in range(h)]
        for i in reversed(range(h)):
            for j in reversed(range(w)):
                later = []
                if i + 1 < h:
                    later.append(need[i + 1][j])
                if j + 1 < w:
                    later.append(need[i][j + 1])
                need[i][j] = max(1, min(later, default=1) - grid[i][j])
        return need[0][0]
    """)
    yield _lesson("matrix", "slope", "grid", _MATRIX,
                  "一步的落差是前后两格数值差的绝对值。让全程的最大落差尽可能小，返回该值，不移动时为 0。", shape, """
        effort = [[0] * w for _ in range(h)]
        for i in range(h):
            for j in range(w):
                options = []
                if i:
                    jump = abs(grid[i][j] - grid[i - 1][j])
                    options.append(max(jump, effort[i - 1][j]))
                if j:
                    jump = abs(grid[i][j] - grid[i][j - 1])
                    options.append(max(jump, effort[i][j - 1]))
                effort[i][j] = min(options, default=0)
        return effort[-1][-1]
    """)


def _matrix_examples(mode, rng):
    cases = [
        [[-4]], [[0]], [[5]], [[0, 1, 2, 3]], [[-2], [3], [-5]],
        [[1, 2], [2, 3]], [[2, -2], [-1, 0]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
        [[-3, -4, -2], [-1, -2, -6]], [[1, 6, 5], [2, 4, 8], [3, 3, 9]],
    ]
    for _ in range(6):
        h, w = rng.randint(2, 4), rng.randint(2, 4)
        cases.append([[rng.randint(-5, 6) for _ in range(w)] for _ in range(h)])
    for i, grid in enumerate(cases):
        h, w = len(grid), len(grid[0])
        cap = i % 7 - 2
        moves = [(0, 1), (1, 0)]
        if mode.startswith("diag"):
            moves.append((1, 1))
        routes = [(0, 0, [grid[0][0]])]
        costs = []
        while routes:
            r, c, values = routes.pop()
            if (r, c) != (h - 1, w - 1):
                for dr, dc in moves:
                    a, b = r + dr, c + dc
                    if a < h and b < w:
                        routes.append((a, b, values + [grid[a][b]]))
                continue
            if mode == "absolute":
                cost = sum(map(abs, values))
            elif mode == "floor":
                cost = min(values)
            elif mode == "ceiling":
                cost = max(values)
            elif mode == "cap":
                cost = max(values) <= cap
            elif mode == "strict":
                cost = all(a < b for a, b in zip(values, values[1:]))
            elif mode == "energy":
                cost = 1 - min(sum(values[:j]) for j in range(len(values) + 1))
            elif mode == "slope":
                cost = max((abs(a - b) for a, b in zip(values, values[1:])), default=0)
            else:
                cost = sum(values)
            costs.append(cost)
        if mode in ("cap", "strict"):
            answer = sum(costs)
        elif mode in ("ways_min", "ways_max"):
            answer = costs.count(min(costs) if mode == "ways_min" else max(costs))
        elif mode in ("max", "diag_max", "floor"):
            answer = max(costs)
        else:
            answer = min(costs)
        yield ([grid, cap] if mode == "cap" else [grid]), answer


_TREES = (
    "n≥1，edges 用 [u,v] 列出一棵无向树的边，点编号为 0 到 n-1。以 0 为根，距离按边数计算。",
    "一棵树有 n 个点，编号从 0 开始，n 为正整数。edges 中每个 [u,v] 是一条双向边。根是 0，每条边长 1。",
    "n 是非空树的点数，0 至 n-1 是各点编号。edges 给出所有无向边 [u,v]。把 0 当作根，每走一条边算一步。",
    "有 n 个站点，编号为 0 到 n-1，n≥1。edges 中的双向线路 [u,v] 恰好构成一棵树。以 0 为根，距离等于经过的线路条数。",
)


def _trees():
    walk = """
        graph = [[] for _ in range(n)]
        for u, v in edges:
            graph[u].append(v)
            graph[v].append(u)
        parent = [-1] * n
        depth = [0] * n
        order = [0]
        for u in order:
            for v in graph[u]:
                if v != parent[u]:
                    parent[v] = u
                    depth[v] = depth[u] + 1
                    order.append(v)
    """
    count = """
        size = [1] * n
        for v in reversed(order[1:]):
            size[parent[v]] += size[v]
    """
    reroot = """
        total = [0] * n
        total[0] = sum(depth)
        for v in order[1:]:
            total[v] = total[parent[v]] + n - 2 * size[v]
    """
    by_point = "按点编号从小到大返回列表，"
    for mode, goal, tail in [
        ("parent", by_point + "列出各点的父节点编号，根填 -1。", "return parent"),
        ("depth", by_point + "列出各点到根的距离。", "return depth"),
        ("children", by_point + "列出各点的直接子节点数。", """
            children = [0] * n
            for v in order[1:]:
                children[parent[v]] += 1
            return children
        """),
        ("farthest", "哪些点离根最远？将它们的编号按升序返回列表。", """
            limit = max(depth)
            return [u for u in range(n) if depth[u] == limit]
        """),
        ("layers", "按距根的距离从 0 到最远，返回每个距离上的点数列表。", """
            levels = [0] * (max(depth) + 1)
            for d in depth:
                levels[d] += 1
            return levels
        """),
        ("height", by_point + "列出各点到其子树内最远点的距离，叶节点记为 0。", """
            height = [0] * n
            for v in reversed(order[1:]):
                u = parent[v]
                height[u] = max(height[u], height[v] + 1)
            return height
        """),
        ("leaves", by_point + "列出以各点为根的子树内有多少个没有子节点的点，含自身。", """
            leaves = [0] * n
            for v in reversed(order):
                if leaves[v] == 0:
                    leaves[v] = 1
                if v != 0:
                    leaves[parent[v]] += leaves[v]
            return leaves
        """),
        ("diameter", "返回任意两点间距离的最大值，只有一个点时返回 0。", """
            height = [0] * n
            best = 0
            for v in reversed(order[1:]):
                u = parent[v]
                best = max(best, height[u] + height[v] + 1)
                height[u] = max(height[u], height[v] + 1)
            return best
        """),
    ]:
        yield _lesson("trees", mode, "n, edges", _TREES, goal, walk, tail)
    for mode, goal, extra, tail in [
        ("size", by_point + "列出各点的子树包含的点数，含自身。", "", "return size"),
        ("edge_use", "对每条边，统计有多少对不同点的唯一路径经过它，点对无序。按 edges 原顺序返回计数列表。", "", """
            result = []
            for u, v in edges:
                branch = size[u] if parent[u] == v else size[v]
                result.append(branch * (n - branch))
            return result
        """),
        ("total", by_point + "列出各点到所有点的距离总和。", reroot, "return total"),
        ("medians", "哪些点到全树所有点的距离之和最小？将所有这样的点编号按升序返回列表。", reroot, """
            best = min(total)
            return [u for u in range(n) if total[u] == best]
        """),
        ("pair_sum", "返回所有不同点组成的无序对之间的距离总和。", "",
         "return sum(s * (n - s) for s in size)"),
    ]:
        yield _lesson("trees", mode, "n, edges", _TREES, goal, walk, count, extra, tail)


def _tree_examples(mode, rng):
    cases = [
        [], [[1, 0]], [[0, 2], [2, 1]], [[1, 0], [2, 0], [3, 0], [4, 0]],
        [[1, 3], [2, 1], [0, 2], [3, 4], [5, 4]],
        [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6]],
    ]
    for _ in range(9):
        labels = list(range(rng.randint(4, 9)))
        rng.shuffle(labels)
        edges = [rng.sample([v, rng.choice(labels[:i])], 2) for i, v in enumerate(labels) if i]
        rng.shuffle(edges)
        cases.append(edges)
    for edges in cases:
        n = len(edges) + 1
        dist = [[0 if u == v else n for v in range(n)] for u in range(n)]
        for u, v in edges:
            dist[u][v] = dist[v][u] = 1
        for k in range(n):
            for u in range(n):
                for v in range(n):
                    dist[u][v] = min(dist[u][v], dist[u][k] + dist[k][v])
        depth = dist[0]
        sub = [[v for v in range(n) if depth[u] + dist[u][v] == depth[v]] for u in range(n)]
        children = [sum(dist[u][v] == 1 for v in sub[u]) for u in range(n)]
        totals = list(map(sum, dist))
        if mode == "edge_use":
            answer = []
            for a, b in edges:
                answer.append(sum(
                    dist[u][v] == min(dist[u][a] + dist[b][v], dist[u][b] + dist[a][v]) + 1
                    for u, v in combinations(range(n), 2)
                ))
        else:
            answer = {
                "parent": [-1] + [next(u for u in range(n) if v in sub[u] and dist[u][v] == 1)
                                  for v in range(1, n)],
                "depth": depth, "children": children, "size": list(map(len, sub)),
                "farthest": [u for u in range(n) if depth[u] == max(depth)],
                "layers": [depth.count(d) for d in range(max(depth) + 1)],
                "height": [max(dist[u][v] for v in sub[u]) for u in range(n)],
                "leaves": [sum(children[v] == 0 for v in row) for row in sub],
                "diameter": max(map(max, dist)), "total": totals,
                "medians": [u for u in range(n) if totals[u] == min(totals)],
                "pair_sum": sum(dist[u][v] for u, v in combinations(range(n), 2)),
            }[mode]
        yield [n, edges], answer


_ROADS = (
    "站点数 n 为正，编号为 0 到 n-1，s 是其中一个。roads 里的 [u,v,w] 表示从 u 到 v 的单行路，费用 w 是正整数。可中转，原地停留免费。",
    "n 个城市编号从 0 开始，n 为正整数，s 是指定城市。roads 中每条 [u,v,w] 只可从 u 走到 v，花费正整数 w。允许换乘，不走路花费 0。",
    "n 是站点数，至少为 1，编号为 0 至 n-1，s 为有效站号。roads 按 [起点,终点,费用] 记录单向线路，费用都是正整数。可换线，留在原地算 0。",
    "在 0 到 n-1 的 n 个地点中指定一点 s，n≥1。roads 中 [u,v,w] 是从 u 到 v 的有向路段，收费 w 为正整数。途中可转向其他路段，不移动时免费。",
)


def _roads():
    build = """
        import heapq
        graph = [[] for _ in range(n)]
        for u, v, w in roads:
            graph[u].append((v, w))
        inf = float("inf")
    """
    path = """
        dist = [inf] * n
        dist[s] = 0
        heap = [(0, s)]
        while heap:
            d, u = heapq.heappop(heap)
            if d != dist[u]:
                continue
            for v, w in graph[u]:
                alt = d + w
                if alt < dist[v]:
                    dist[v] = alt
                    heapq.heappush(heap, (alt, v))
    """
    vector = "return [x if x != inf else -1 for x in dist]"
    forward = "按编号顺序返回从 s 到各点的最低总费用列表，无法到达填 -1。"
    for mode, extra, goal, setup, relax in [
        ("all", "", forward, build, path),
        ("incoming", "", "按编号顺序返回各点前往 s 的最低总费用列表，去不了填 -1。",
         build.replace("graph[u].append((v, w))", "graph[v].append((u, w))"), path),
        ("peak", "", "一条路线的费用改为所走各段中的最高单价，原地为 0。按编号顺序返回从 s 到各点的最小路线费用列表，不通填 -1。",
         build, path.replace("alt = d + w", "alt = max(d, w)")),
        ("square", "", "把每段费用都改为原费用的平方，再按段求和。" + forward,
         build, path.replace("alt = d + w", "alt = d + w * w")),
        ("tax", ", fee", "fee 是非负整数。每经过一个路段加收 fee。" + forward,
         build, path.replace("alt = d + w", "alt = d + w + fee")),
        ("limit", ", cap", "cap 是非负整数。禁止走单段费用高于 cap 的路。" + forward,
         build.replace("graph[u].append", "if w <= cap:\n                graph[u].append"), path),
    ]:
        yield _lesson("roads", mode, "n, roads, s" + extra, _ROADS, goal, setup, relax, vector)
    for mode, extra, goal, tail in [
        ("target", ", t", "t 是有效地点编号。返回从 s 到 t 的最低总费用，不通则返回 -1。",
         "return dist[t] if dist[t] != inf else -1"),
        ("budget", ", budget", "预算 budget 是非负整数。返回从 s 出发总费用不超过预算就能到达的不同地点数，含 s。",
         "return sum(d <= budget for d in dist)"),
        ("sum", "", "从 s 到每个可达点分别选总费用最低的路线。返回这些最低总费用之和。",
         "return sum(d for d in dist if d != inf)"),
        ("farthest", "", "对从 s 可达的地点分别计算最低总费用，含 s。把其中该值最大的地点编号按升序返回列表。", """
            far = max(d for d in dist if d != inf)
            return [v for v in range(n) if dist[v] == far]
         """),
        ("cover", "", "求使 s 能分别到达每个地点的最小单次预算，每次独立出发。只要有地点去不了就返回 -1。",
         "return -1 if inf in dist else max(dist)"),
    ]:
        yield _lesson("roads", mode, "n, roads, s" + extra, _ROADS, goal, build, path, tail)
    yield _lesson("roads", "round", "n, roads, s", _ROADS,
                  "从 s 到每个地点再返回 s，去回可走不同路线。按编号顺序返回各地的最低往返总费用列表，不能往返填 -1。",
                  build, "def costs(graph):\n" + indent(dedent(path).strip() + "\nreturn dist", "    "), """
        outbound = costs(graph)
        back = [[] for _ in range(n)]
        for u, v, w in roads:
            back[v].append((u, w))
        inbound = costs(back)
        return [a + b if a + b != inf else -1 for a, b in zip(outbound, inbound)]
    """)
    yield _lesson("roads", "free", "n, roads, s, t", _ROADS,
                  "可任选至多一段免费，t 是有效地点编号。返回从 s 到 t 的最低总费用，不通则返回 -1。",
                  build, """
        dist = [[inf, inf] for _ in range(n)]
        dist[s][0] = 0
        heap = [(0, s, 0)]
        while heap:
            d, u, used = heapq.heappop(heap)
            if d != dist[u][used]:
                continue
            for v, w in graph[u]:
                if d + w < dist[v][used]:
                    dist[v][used] = d + w
                    heapq.heappush(heap, (d + w, v, used))
                if not used and d < dist[v][1]:
                    dist[v][1] = d
                    heapq.heappush(heap, (d, v, 1))
        best = min(dist[t])
        return best if best != inf else -1
    """)


def _road_examples(mode, rng):
    cases = [
        (1, [], 0), (2, [[0, 1, 2]], 1), (3, [], 2), (2, [[0, 0, 3], [0, 1, 1]], 0),
        (4, [[0, 2, 9], [0, 1, 3], [1, 2, 4], [2, 0, 1], [2, 3, 3]], 0),
        (3, [[0, 1, 2], [0, 2, 2], [2, 0, 8], [0, 1, 1], [1, 2, 1]], 0),
        (4, [[3, 0, 4], [3, 2, 3], [2, 0, 3], [0, 3, 2], [0, 1, 2]], 3),
        (3, [[1, 0, 5], [1, 2, 5], [2, 0, 8], [0, 1, 7]], 1),
    ]
    for _ in range(8):
        n = rng.randint(3, 6)
        roads = [[rng.randrange(n), rng.randrange(n), rng.randint(1, 9)] for _ in range(2 * n)]
        cases.append((n, roads, rng.randrange(n)))
    for i, (n, roads, s) in enumerate(cases):
        cap = i % 7
        fee = i % 4
        budget = i % 9
        t = (s + 1) % n if i < 4 else (2 if i == 4 else rng.randrange(n))

        def costs(start):
            best = [-1] * n
            routes = [(start, {start}, [])]
            while routes:
                u, visited, tolls = routes.pop()
                cost = sum(tolls)
                if mode == "peak":
                    cost = max(tolls, default=0)
                elif mode == "square":
                    cost = sum(w * w for w in tolls)
                elif mode == "tax":
                    cost += len(tolls) * fee
                elif mode == "free":
                    cost -= max(tolls, default=0)
                if best[u] < 0 or cost < best[u]:
                    best[u] = cost
                for a, v, w in roads:
                    if a == u and v not in visited and (mode != "limit" or w <= cap):
                        routes.append((v, visited | {v}, tolls + [w]))
            return best

        outgoing = costs(s)
        args = [n, roads, s]
        extra = {"tax": fee, "limit": cap, "target": t, "free": t, "budget": budget}
        if mode in extra:
            args.append(extra[mode])
        if mode in ("incoming", "round"):
            incoming = [costs(v)[s] for v in range(n)]
            answer = incoming if mode == "incoming" else [
                -1 if min(a, b) < 0 else a + b for a, b in zip(outgoing, incoming)
            ]
        elif mode in ("target", "free"):
            answer = outgoing[t]
        elif mode == "budget":
            answer = sum(0 <= d <= budget for d in outgoing)
        elif mode == "farthest":
            answer = [v for v in range(n) if outgoing[v] == max(outgoing)]
        elif mode == "sum":
            answer = sum(d for d in outgoing if d >= 0)
        elif mode == "cover":
            answer = -1 if -1 in outgoing else max(outgoing)
        else:
            answer = outgoing
        yield args, answer


_TERRAIN = (
    "grid 是非空的矩形整数矩阵，至少一行一列。1 为陆地，0 为水。",
    "一幅地图用 grid 表示，它是行列数都为正的二维列表。每格是整数 0 或 1，分别代表水和陆地。",
    "grid 给出一张由 0 和 1 组成的矩形格子图，至少有一个格子，整数 1 标记陆地，整数 0 标记水。",
    "勘测结果 grid 是行、列均非空的矩形矩阵。水域填整数 0，陆地填整数 1。",
)


def _terrain():
    moves = "((-1, 0), (1, 0), (0, -1), (0, 1))"
    diagonal = moves[:-1] + ", (1, 1), (1, -1), (-1, 1), (-1, -1))"
    four = "同类格子上下左右相邻就连成一片。"
    eight = "陆地格子共边或只共角都能连成一片。"
    lake = "不接触矩阵边界的整片水域算一个湖。"
    shore = "陆地与水或矩阵外相接的每条格边长 1，计入周长。"
    for mode, goal, target, metric, condition, summary in [
        ("land", four + "返回陆地的片数。", 1, "area", "", "len(values)"),
        ("largest", four + "返回最大一片陆地的格子数，没有陆地返回 0。", 1, "area", "", "max(values, default=0)"),
        ("profile", four + "按从小到大的顺序，返回每片陆地的格子数列表，保留相同大小的各片。", 1, "area", "", "sorted(values)"),
        ("diagonal", eight + "返回陆地的片数。", 1, "area", "", "len(values)"),
        ("diagonal_max", eight + "返回最大一片陆地的格子数，没有陆地返回 0。", 1, "area", "", "max(values, default=0)"),
        ("lakes", four + lake + "返回湖的个数。", 0, "area", "not border", "len(values)"),
        ("water", four + lake + "返回所有湖的总格子数。", 0, "area", "not border", "sum(values)"),
        ("shore", four + shore + "返回所有陆地的周长总和。", 1, "perimeter", "", "sum(values)"),
        ("coast", four + shore + "返回单片陆地的最大周长，没有陆地返回 0。", 1, "perimeter", "", "max(values, default=0)"),
        ("inner", four + "返回所有不接触矩阵边界的陆地片各自的格子数，按升序列出并保留重复值。", 1, "area", "not border", "sorted(values)"),
        ("border", four + "返回接触矩阵边界的各片陆地的总格子数，每片算上整片。", 1, "area", "border", "sum(values)"),
        ("across", four + "返回既碰到第一行又碰到最后一行的陆地片数。只有一行时该行兼作首尾。", 1, "area", "top and bottom", "len(values)"),
        ("single", four + "有多少片陆地只占一个格子？返回这个数量。", 1, "area", "", "values.count(1)"),
    ]:
        directions = diagonal if mode.startswith("diagonal") else moves
        start = "area = 0"
        visit = "area += 1"
        if condition == "top and bottom":
            start += "\n        top = bottom = False"
            visit += "\n            top |= r == 0\n            bottom |= r == rows - 1"
        elif condition:
            start += "\n        border = False"
            visit += "\n            border |= r in (0, rows - 1) or c in (0, cols - 1)"
        if metric == "perimeter":
            start = "perimeter = 0"
            visit = "perimeter += 4"
        edge = "perimeter -= 1\n                    " if metric == "perimeter" else ""
        save = f"values.append({metric})"
        if condition:
            save = f"if {condition}:\n            " + save
        body = f"""
rows, cols = len(grid), len(grid[0])
seen = set()
values = []
for i in range(rows):
    for j in range(cols):
        if grid[i][j] != {target} or (i, j) in seen:
            continue
        seen.add((i, j))
        stack = [(i, j)]
        {start}
        while stack:
            r, c = stack.pop()
            {visit}
            for dr, dc in {directions}:
                a, b = r + dr, c + dc
                if 0 <= a < rows and 0 <= b < cols and grid[a][b] == {target}:
                    {edge}if (a, b) not in seen:
                        seen.add((a, b))
                        stack.append((a, b))
        {save}
return {summary}
"""
        yield _lesson("terrain", mode, "grid", _TERRAIN, goal, body)


def _terrain_examples(mode, rng):
    cases = [
        [[0]], [[1]], [[1, 0, 1, 1]], [[0], [1], [0]], [[1, 0], [0, 1]],
        [[1, 1], [1, 1]], [[1, 1, 1], [1, 0, 1], [1, 1, 1]],
        [[0, 0, 0, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
        [[1, 1, 1, 1, 1], [1, 0, 0, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 1]],
        [[1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 0, 1]],
    ]
    for _ in range(6):
        rows, cols = rng.randint(2, 5), rng.randint(2, 5)
        cases.append([[rng.randrange(2) for _ in range(cols)] for _ in range(rows)])
    for grid in cases:
        rows, cols = len(grid), len(grid[0])
        target = 0 if mode in ("lakes", "water") else 1
        parts = []
        for r, row in enumerate(grid):
            for c, value in enumerate(row):
                if value != target:
                    continue
                touching = []
                for part in parts:
                    if mode.startswith("diagonal"):
                        adjacent = any(max(abs(a - r), abs(b - c)) == 1 for a, b in part)
                    else:
                        adjacent = any(abs(a - r) + abs(b - c) == 1 for a, b in part)
                    if adjacent:
                        touching.append(part)
                parts = [part for part in parts if part not in touching]
                parts.append({(r, c)}.union(*touching))
        inner = [p for p in parts if all(0 < r < rows - 1 and 0 < c < cols - 1 for r, c in p)]
        sizes = list(map(len, parts))
        contours = [
            4 * len(p) - 2 * sum(abs(a - r) + abs(b - c) == 1 for (a, b), (r, c) in combinations(p, 2))
            for p in parts
        ]
        answer = {
            "land": len(parts), "largest": max(sizes, default=0), "profile": sorted(sizes),
            "diagonal": len(parts), "diagonal_max": max(sizes, default=0),
            "lakes": len(inner), "water": sum(map(len, inner)),
            "shore": sum(contours), "coast": max(contours, default=0),
            "inner": sorted(map(len, inner)), "border": sum(sizes) - sum(map(len, inner)),
            "across": sum(min(p)[0] == 0 and max(p)[0] == rows - 1 for p in parts),
            "single": sizes.count(1),
        }[mode]
        yield [grid], answer


_BOARDS = (
    "board 是矩形字符串列表，含一个起点 S、一个终点 T，其余字符为通道 . 或墙 #。默认不能落在墙上或越界。",
    "地图 board 用等长字符串逐行给出。唯一的 S 和 T 分别是起终点，. 表示空地，# 表示墙。一般只能落在图内非墙格。",
    "board 每行是一个字符串，各行等长。S、T 各出现一次，分别是起点和终点。其余格子为 . 或 #，默认不可出界或踏入 #。",
    "一张棋盘按行存成等长字符串列表 board。起点 S 和终点 T 各一个，. 是通路，# 是墙。除特别说明外不走墙、不越界。",
)


def _boards():
    orthogonal = "每步向上、下、左、右之一移动一格。"
    shortest = "返回从 S 到 T 的最少步数，走不到返回 -1。"
    cross = "((-1, 0), (1, 0), (0, -1), (0, 1))"
    diagonal = "((-1, -1), (-1, 1), (1, -1), (1, 1))"
    knight = "((-2, -1), (-2, 1), (-1, -2), (1, -2), (-1, 2), (1, 2), (2, -1), (2, 1))"
    start = """
        from collections import deque
        h, w = len(board), len(board[0])
        for r, row in enumerate(board):
            if "S" in row:
                start = (r, row.index("S"))
                break
    """
    for mode, goal, moves in [
        ("walk", orthogonal, cross),
        ("eight", "每步走到共边或共角的相邻格，斜走时只检查落点。", cross[:-1] + ", " + diagonal[1:]),
        ("diagonal", "只能沿四个斜向之一走一格，只检查落点。", diagonal),
        ("knight", "每步跳到行列坐标差的绝对值分别为 1、2 或 2、1 的格子，只检查落点。", knight),
        ("forward", "每步只许向右或向下走一格。", "((1, 0), (0, 1))"),
        ("slant", "每步可走右、下或右下一格，斜走只检查落点。", "((1, 0), (0, 1), (1, 1))"),
        ("horizontal", orthogonal + "同一行首尾相邻，允许左右绕回。", cross),
        ("vertical", orthogonal + "同一列首尾相邻，允许上下绕回。", cross),
        ("wrap", orthogonal + "行和列都首尾相接，越过任一边就从对边绕回。", cross),
        ("reach", orthogonal + "返回从 S 能到达的不同格子数，含 S，允许经过 T 后继续走。", cross),
    ]:
        x = "(r + dr) % h" if mode in ("vertical", "wrap") else "r + dr"
        y = "(c + dc) % w" if mode in ("horizontal", "wrap") else "c + dc"
        check = 'if board[r][c] == "T":\n        return d' if mode != "reach" else ""
        result = "len(seen)" if mode == "reach" else "-1"
        body = f"""
queue = deque([(start, 0)])
seen = {{start}}
while queue:
    (r, c), d = queue.popleft()
    {check}
    for dr, dc in {moves}:
        x, y = {x}, {y}
        if 0 <= x < h and 0 <= y < w and board[x][y] != "#" and (x, y) not in seen:
            seen.add((x, y))
            queue.append(((x, y), d + 1))
return {result}
"""
        yield _lesson("boards", mode, "board", _BOARDS, goal if mode == "reach" else goal + shortest, start, body)
    for limit in (1, 2):
        goal = orthogonal + f"允许整条路线最多共踏入 {limit} 次墙格，每次都计数。" + shortest
        yield _lesson("boards", f"break{limit}", "board", _BOARDS, goal, start, f"""
            queue = deque([(start, 0, 0)])
            seen = {{(start, 0)}}
            while queue:
                (r, c), used, d = queue.popleft()
                if board[r][c] == "T":
                    return d
                for dr, dc in {cross}:
                    x, y = r + dr, c + dc
                    if 0 <= x < h and 0 <= y < w:
                        count = used + (board[x][y] == "#")
                        key = ((x, y), count)
                        if count <= {limit} and key not in seen:
                            seen.add(key)
                            queue.append(((x, y), count, d + 1))
            return -1
        """)
    yield _lesson("boards", "ways", "board", _BOARDS,
                  orthogonal + "从 S 到 T 步数最少的不同走法有多少种？经过的格子序列不同就算不同，走不到返回 0。",
                  start, f"""
        queue = deque([start])
        dist = {{start: 0}}
        ways = {{start: 1}}
        while queue:
            r, c = queue.popleft()
            if board[r][c] == "T":
                return ways[r, c]
            step = dist[r, c] + 1
            for dr, dc in {cross}:
                x, y = r + dr, c + dc
                if 0 <= x < h and 0 <= y < w and board[x][y] != "#":
                    if (x, y) not in dist:
                        dist[x, y] = step
                        ways[x, y] = 0
                        queue.append((x, y))
                    if dist[x, y] == step:
                        ways[x, y] += ways[r, c]
        return 0
    """)


def _board_answer(board, mode):
    height, width = len(board), len(board[0])
    cells = [(r, c) for r in range(height) for c in range(width)]
    start = next((r, c) for r, c in cells if board[r][c] == "S")
    end = next((r, c) for r, c in cells if board[r][c] == "T")

    def adjacent(u, v):
        dr, dc = v[0] - u[0], v[1] - u[1]
        a, b = abs(dr), abs(dc)
        if mode == "eight":
            return max(a, b) == 1
        if mode == "diagonal":
            return a == b == 1
        if mode == "knight":
            return a * b == 2
        if mode in ("forward", "slant"):
            return dr >= 0 and dc >= 0 and (a + b == 1 or (mode == "slant" and a == b == 1))
        if mode in ("vertical", "wrap"):
            a = min(a, height - a)
        if mode in ("horizontal", "wrap"):
            b = min(b, width - b)
        return a + b == 1

    limit = {"break1": 1, "break2": 2}.get(mode, 0)
    states = [(cell, k) for cell in cells for k in range(limit + 1)]
    edges = []
    for u, k in states:
        for v in cells:
            j = k + (board[v[0]][v[1]] == "#")
            if j <= limit and adjacent(u, v):
                edges.append(((u, k), (v, j)))
    distance = {(start, 0): 0}
    for _ in range(len(states)):
        old = distance.copy()
        for u, v in edges:
            if u in old and (v not in distance or distance[v] > old[u] + 1):
                distance[v] = old[u] + 1
        if old == distance:
            break
    if mode == "reach":
        return len(distance)
    if mode == "ways":
        count = {(start, 0): 1}
        for v in sorted(distance, key=distance.get):
            if v not in count:
                count[v] = sum(count[u] for u, dest in edges
                               if dest == v and u in count and distance[u] + 1 == distance[v])
        return count.get((end, 0), 0)
    return min((d for (v, k), d in distance.items() if v == end), default=-1)


def _board_examples(mode, rng):
    boards = [
        ["ST"], ["TS"], ["S#T"], ["T", "#", "S"], ["S##T"], ["S###T"],
        ["S.", ".T"], ["S#", "#T"], ["S..", "...", "..T"],
        ["S#.", "..T"], ["..T", ".#.", "S.."], ["T...", "###.", "...S"],
    ]
    for _ in range(6):
        h, w = rng.randint(2, 4), rng.randint(3, 5)
        cells = rng.choices([".", "#"], weights=[3, 2], k=h * w)
        a, b = rng.sample(range(len(cells)), 2)
        cells[a], cells[b] = "S", "T"
        boards.append(["".join(cells[r:r + w]) for r in range(0, len(cells), w)])
    for board in boards:
        yield [board], _board_answer(board, mode)


_JOBS = (
    "任务数 n 为正，编号 0 到 n-1。rules 无重复，每项 [u,v] 要求 u 完成后 v 才能开始。每任务用一轮，从第 1 轮起可无限并行。",
    "任务从 0 编到 n-1，n 为正整数。rules 中的 [u,v] 表示 v 必须在 u 结束后启动，记录互不重复。第 1 轮开工，每项占一轮，并行数不限。",
    "n 为任务数，至少有一个，编号为 0 至 n-1。rules 用不重复的 [u,v] 表示任务 u 要比 v 早完成。各占一轮，从第 1 轮开始，同轮可做多项。",
    "有 n 个工序，n≥1，编号从 0 开始。rules 里的 [u,v] 要求 v 的轮次晚于 u，约束没有重复。每项耗时一轮，首轮记 1，可任意并行。",
)


def _jobs():
    setup = """
        after = [[] for _ in range(n)]
        need = [0] * n
        for u, v in rules:
            after[u].append(v)
            need[v] += 1
        ready = [i for i in range(n) if need[i] == 0]
        order = []
    """
    process = """
        while ready:
            u = ready.pop()
            order.append(u)
            for v in after[u]:
                need[v] -= 1
                if need[v] == 0:
                    ready.append(v)
    """
    for mode, goal, pop, result in [
        ("possible", "返回是否能完成所有任务的布尔值。", "u = ready.pop()", "len(order) == n"),
        ("least", "若改为一次只做一个，返回字典序最小的完整任务编号序列，无法完成则返回空列表。",
         "u = min(ready)\n            ready.remove(u)", "order if len(order) == n else []"),
        ("greatest", "若改为一次只做一个，返回字典序最大的完整任务编号序列，无法完成则返回空列表。",
         "u = max(ready)\n            ready.remove(u)", "order if len(order) == n else []"),
        ("unique", "若改为一次只做一个，是否恰好存在一种完成全部任务的先后顺序？返回布尔值。",
         "if len(ready) != 1:\n                return False\n            u = ready.pop()", "len(order) == n"),
        ("blocked", "返回始终无法完成的任务编号列表，按升序排列，受牵连的后续任务也算。",
         "u = ready.pop()", "[v for v in range(n) if need[v] > 0]"),
        ("done", "即使有任务永远做不了，也尽量完成其余任务。返回最多能完成的任务数。", "u = ready.pop()", "len(order)"),
    ]:
        yield _lesson("jobs", mode, "n, rules", _JOBS, goal, setup,
                      process.replace("u = ready.pop()", pop), "return " + result)
    timed = process.replace("need[v] -= 1", "day[v] = max(day[v], day[u] + 1)\n                need[v] -= 1")
    for mode, goal, tail in [
        ("rounds", "按编号顺序返回各任务最早能完成的轮次列表，永远无法完成的任务填 -1。",
         "return [day[i] if need[i] == 0 else -1 for i in range(n)]"),
        ("duration", "返回完成全部任务最少要几轮，无法全部完成返回 -1。",
         "return max(day) if len(order) == n else -1"),
        ("peak", "每项都尽早做，返回最忙一轮的任务数，若无法全部完成则返回 -1。", """
            if len(order) != n:
                return -1
            counts = [0] * (n + 1)
            for d in day:
                counts[d] += 1
            return max(counts)
        """),
        ("final", "所有任务都尽早做，返回最后一轮完成的任务编号升序列表，无法全部完成时返回空列表。", """
            if len(order) != n:
                return []
            last = max(day)
            return [i for i in range(n) if day[i] == last]
        """),
        ("waiting", "各任务尽早开工，开始前已过的轮数算其等待时间。返回总等待时间，无法全部完成返回 -1。",
         "return sum(day) - n if len(order) == n else -1"),
        ("deadline", "若要用最少轮数做完全部任务，按编号返回每项最晚可安排的轮次列表，不能全部完成返回空列表。", """
            if len(order) != n:
                return []
            latest = [max(day)] * n
            for u in reversed(order):
                for v in after[u]:
                    latest[u] = min(latest[u], latest[v] - 1)
            return latest
        """),
    ]:
        yield _lesson("jobs", mode, "n, rules", _JOBS, goal, setup, "day = [1] * n", timed, tail)
    yield _lesson("jobs", "chains", "n, rules", _JOBS,
                  "直接约束首尾串联形成任务链，单项也算。返回任务数最多的不同链的条数，不能全部完成返回 0。", setup, """
        length = [1] * n
        ways = [1] * n
        while ready:
            u = ready.pop()
            order.append(u)
            for v in after[u]:
                if length[u] + 1 > length[v]:
                    length[v] = length[u] + 1
                    ways[v] = ways[u]
                elif length[u] + 1 == length[v]:
                    ways[v] += ways[u]
                need[v] -= 1
                if need[v] == 0:
                    ready.append(v)
        if len(order) != n:
            return 0
        best = max(length)
        return sum(ways[i] for i in range(n) if length[i] == best)
    """)


def _job_examples(mode, rng):
    cases = [
        (1, []), (1, [[0, 0]]), (4, []), (3, [[2, 1], [1, 0]]),
        (4, [[0, 1], [0, 2], [2, 3], [1, 3]]),
        (5, [[1, 2], [2, 1], [2, 4], [0, 3]]),
        (6, [[0, 2], [2, 4], [4, 5], [1, 3]]),
        (5, [[0, 1], [0, 2], [1, 2], [2, 3], [2, 4]]),
    ]
    for i in range(7):
        n = rng.randint(3, 6)
        order = rng.sample(range(n), n)
        pairs = combinations(order, 2) if i % 2 == 0 else permutations(order, 2)
        cases.append((n, [[a, b] for a, b in pairs if rng.random() < .35]))
    for n, rules in cases:
        prerequisites = [{u for u, v in rules if v == i} for i in range(n)]
        finished = set()
        rounds = [-1] * n
        for step in range(1, n + 1):
            batch = {v for v in range(n) if v not in finished and prerequisites[v] <= finished}
            if not batch:
                break
            for v in batch:
                rounds[v] = step
            finished.update(batch)
        ok = len(finished) == n
        if mode in ("least", "greatest", "unique"):
            orders = [list(p) for p in permutations(range(n)) if all(p.index(u) < p.index(v) for u, v in rules)]
            if mode == "unique":
                answer = len(orders) == 1
            else:
                answer = (orders[0] if mode == "least" else orders[-1]) if orders else []
        elif mode in ("chains", "deadline"):
            chains = [(i,) for i in finished] if ok else []
            for chain in chains:
                chains.extend(chain + (v,) for u, v in rules if u == chain[-1])
            if mode == "chains":
                answer = sum(len(chain) == max(rounds) for chain in chains)
            else:
                answer = [max(rounds) + 1 - max(len(c) for c in chains if c[0] == u)
                          for u in range(n)] if ok else []
        else:
            answer = {
                "possible": ok, "rounds": rounds, "duration": max(rounds) if ok else -1,
                "peak": max(rounds.count(d) for d in rounds) if ok else -1,
                "final": [i for i in range(n) if rounds[i] == max(rounds)] if ok else [],
                "waiting": sum(d - 1 for d in rounds) if ok else -1,
                "blocked": sorted(set(range(n)) - finished), "done": len(finished),
            }[mode]
        yield [n, rules], answer


_LINKS = (
    "点数 n 为正，编号为 0 到 n-1。links 中每个 [u,v,w] 代表一条可选的双向连线，费用 w 是正整数。可有平行边和自环。互通的点为一组，孤点也算。",
    "有 n 个村庄，编号从 0 开始，n 为正整数。links 的 [u,v,w] 表示造一条双向路要花正整数 w，可重边或自连。按能否往来分组，孤村自成一组。",
    "n 是站点数，至少为 1，站号为 0 至 n-1。links 用 [u,v,w] 记录无向边的两端 u、v 和正整数费用 w，允许重边和自环。互通算一组，孤点单列。",
    "要给 0 到 n-1 这 n 个地点选线，n≥1。links 用 [u,v,w] 记录双向线路和正整数价格，可重复或首尾相同。直接或间接相连的点归一组，孤点也算。",
)


def _links():
    tree = "恰选 n-1 条线让所有点互通。"
    forest = "保留原本能互通的每对点之间的连通性，并将所选条数减到最少。"
    parts = "k 是 1 到 n 的整数。恰选 n-k 条线使最终有 k 组。"
    empty = "只有一个点返回 0，无法连通返回 -1。"
    merge = """
        parent = list(range(n))
        def root(x):
            while x != parent[x]:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        costs = []
        for u, v, w in ordered:
            a, b = root(u), root(v)
            if a != b:
                parent[a] = b
                costs.append(w)
    """
    for mode, extra, goal, descending, result in [
        ("min", "", tree + "返回最低总费用，做不到返回 -1。", False,
         "return sum(costs) if len(costs) == n - 1 else -1"),
        ("max", "", tree + "返回最高总费用，做不到返回 -1。", True,
         "return sum(costs) if len(costs) == n - 1 else -1"),
        ("bottleneck", "", tree + "使其中最贵一条尽可能便宜，返回该单价。" + empty, False,
         "return max(costs, default=0) if len(costs) == n - 1 else -1"),
        ("floor", "", tree + "使其中最便宜一条尽可能贵，返回该单价。" + empty, True,
         "return min(costs, default=0) if len(costs) == n - 1 else -1"),
        ("forest", "", forest + "在此前提下返回最低总费用。", False, "return sum(costs)"),
        ("expensive", "", forest + "在此前提下返回最高总费用。", True, "return sum(costs)"),
        ("savings", "", forest + "相较于全选，返回最多能节省的费用。", False,
         "return sum(w for u, v, w in links) - sum(costs)"),
        ("split", ", k", parts + "返回最低总费用，无解返回 -1。", False,
         "return sum(costs[:n - k]) if len(costs) >= n - k else -1"),
        ("split_max", ", k", parts + "返回最高总费用，无解返回 -1。", True,
         "return sum(costs[:n - k]) if len(costs) >= n - k else -1"),
        ("profile", "", tree + "使总费用最低，返回所选单价的升序列表，保留重复值。无解返回空列表。", False,
         "return costs if len(costs) == n - 1 else []"),
        ("cap", ", cap", "非负整数 cap 限制每条所选连线的单价，允许等于上限。返回能达到的最少组数。", False,
         "return n - sum(w <= cap for w in costs)"),
        ("budget", ", budget", "总费用不得超过非负整数 budget，返回能达到的最少组数。", False, """
            groups = n
            for w in costs:
                if budget < w:
                    break
                budget -= w
                groups -= 1
            return groups
        """),
    ]:
        order = "ordered = sorted(links, key=lambda e: e[2]" + (", reverse=True)" if descending else ")")
        yield _lesson("links", mode, "n, links" + extra, _LINKS, goal, order, merge, result)
    numbered = merge.replace("costs = []", "chosen = []").replace(
        "for u, v, w in ordered:", "for i, (u, v, w) in ordered:"
    ).replace("costs.append(w)", "chosen.append(i)")
    yield _lesson("links", "indices", "n, links", _LINKS,
                  tree + "总费用越低越好。返回所选线在 links 中从 0 起的下标升序列表，总价并列取字典序最小者，无解返回空列表。",
                  "ordered = sorted(enumerate(links), key=lambda item: item[1][2])", numbered,
                  "return sorted(chosen) if len(chosen) == n - 1 else []")


def _forest_options(n, links):
    """Enumerate possible acyclic choices, including the empty choice."""
    for count in range(min(n - 1, len(links)) + 1):
        for picked in combinations(range(len(links)), count):
            blocks = [{v} for v in range(n)]
            for i in picked:
                u, v, _ = links[i]
                incident = [block for block in blocks if u in block or v in block]
                if len(incident) < 2:
                    break
                blocks = [block for block in blocks if block not in incident]
                blocks.append(incident[0] | incident[1])
            else:
                costs = sorted(links[i][2] for i in picked)
                yield len(blocks), sum(costs), costs, list(picked)


def _link_examples(mode, rng):
    cases = [
        (1, []), (1, [[0, 0, 7]]), (3, []), (2, [[1, 0, 9], [0, 1, 2], [0, 1, 2]]),
        (4, [[0, 2, 3], [1, 3, 1], [2, 2, 2]]),
        (4, [[1, 2, 3], [2, 3, 2], [0, 3, 3], [0, 2, 3], [3, 1, 2]]),
        (3, [[0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        (5, [[0, 4, 2], [4, 1, 5], [1, 3, 1], [2, 3, 2], [0, 0, 9]]),
    ]
    for _ in range(7):
        n = rng.randint(3, 6)
        links = [[rng.randrange(n), rng.randrange(n), rng.randint(1, 6)] for _ in range(rng.randint(4, 9))]
        cases.append((n, links))
    for i, (n, links) in enumerate(cases):
        choices = list(_forest_options(n, links))
        groups = min(p[0] for p in choices)
        forests = [p[1] for p in choices if p[0] == groups]
        complete = [(cost, indices, weights) for g, cost, weights, indices in choices if g == 1]
        args = [n, links]
        if mode in ("split", "split_max"):
            k = 1 + i % n
            args.append(k)
            select = min if mode == "split" else max
            answer = select((cost for g, cost, *_ in choices if g == k), default=-1)
        elif mode == "cap":
            cap = i % 6
            args.append(cap)
            answer = min(g for g, _, weights, _ in choices if all(w <= cap for w in weights))
        elif mode == "budget":
            budget = (i * 3) % 13
            args.append(budget)
            answer = min(g for g, cost, *_ in choices if cost <= budget)
        else:
            answer = {
                "min": min((p[0] for p in complete), default=-1),
                "max": max((p[0] for p in complete), default=-1),
                "bottleneck": min((max(p[2], default=0) for p in complete), default=-1),
                "floor": max((min(p[2], default=0) for p in complete), default=-1),
                "forest": min(forests), "expensive": max(forests),
                "savings": sum(w for u, v, w in links) - min(forests),
                "profile": min(complete)[2] if complete else [],
                "indices": min(complete)[1] if complete else [],
            }[mode]
        yield args, answer


_FAMILIES = (
    (_groups, _group_examples),
    (_trees, _tree_examples),
    (_roads, _road_examples),
    (_terrain, _terrain_examples),
    (_boards, _board_examples),
    (_jobs, _job_examples),
    (_links, _link_examples),
    (_matrix, _matrix_examples),
)
_LESSONS = []
_REFERENCES = {}
for _build, _reference in _FAMILIES:
    for _item in _build():
        if _item.source in _REFERENCES:
            raise ValueError(f"Repeated network program in {_item.family}/{_item.mode}")
        _LESSONS.append(_item)
        _REFERENCES[_item.source] = (_reference, _item.mode)


def samples():
    """Yield each Chinese request, its Python solution text and its family."""
    for lesson in _LESSONS:
        for question in lesson.prompts:
            yield question, lesson.source, lesson.family


def examples(source, seed=412):
    """Return fresh pairs of positional arguments and expected JSON values."""
    reference, mode = _REFERENCES[source]
    return list(reference(mode, Random(seed)))
