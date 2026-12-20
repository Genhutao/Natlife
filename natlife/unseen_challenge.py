"""Held-out evaluation only. Never pass cases or references to the model.

Each large family admits a closed form, checked on scaled-down instances.
Passing the examples does not prove an asymptotic time bound.
"""

from itertools import combinations
from random import Random

TASKS = [
    "给定整数列表 a，长度 n 为 0 到 30000，元素绝对值不超过 1000000。"
    "对每个非空连续子数组求最大值减最小值，返回这些差的整数总和，空列表返回 0。要求 O(n) 时间。",
    "给定整数列表 a，长度 n 为 1 到 30000，元素在 [-100000,100000]。"
    "返回最长严格递增子序列的个数对 1000000007 取模的整数结果。下标序列不同就分别计数。要求 O(n log n) 时间。",
    "给定长度 n 为 1 到 30000 的小写英文字母串 s，返回使 s[i:]+s[:i] 字典序最小的最小整数下标 i，"
    "其中 0<=i<n。要求 O(n) 时间。",
    "给定列表 jobs，长度 n 为 0 到 20000，每项是整数列表 [l,r,w]，表示占用半开区间 [l,r) 可获收益 w。"
    "0<=l<r<=10^9，|w|<=10^6。选若干互不重叠的项，可首尾相接，可不选。返回最大整数总收益。要求 O(n log n) 时间。",
    "给定整数 n (1 到 8000) 和无向树的边列表 edges，每条边为整数列表 [u,v]，节点编号为 0 到 n-1。"
    "返回长度 n 的整数列表，第 i 项为节点 i 到所有节点的距离之和，距离按边数计，下标从 0 开始。要求 O(n) 时间。",
    "给定 m 行 n 列的二维整数列表 grid 和整数 k，1<=m,n<=150，0<=k<=10。"
    "0 表示空地，1 表示障碍。左上角和右下角均为空地。每步走到上下左右相邻格，最多走入障碍格 k 次。"
    "返回左上到右下的最少步数，无法到达返回 -1。要求 O(m*n*(k+1)) 时间。",
    "给定整数列表 a 和整数 k，长度 n 为 2 到 30000，元素绝对值不超过 10^9，1<=k<=n*(n-1)/2。"
    "将所有 i<j 的 |a[i]-a[j]| 从小到大排列，保留重复值，返回第 k 个整数，k 从 1 开始。要求 O(n log n+n log(2+max(a)-min(a))) 时间。",
    "给定长度 n 为 0 到 4000 的小写英文字母串 s，只能在末尾追加小写英文字母。"
    "返回能得到的最短回文字符串，已是回文则原样返回，空串也是回文。要求 O(n) 时间。",
    "给定整数列表 a，长度 n 为 0 到 100，元素在 [0,100]。每次任选一个元素删除，"
    "得分为该元素与删除前当前左右紧邻元素三者的乘积，缺失的邻居按 1 计。删光后返回最大整数总分，空列表返回 0。要求 O(n^3) 时间。",
    "给定整数 n (1 到 10000) 和无向边列表 edges (长度 m 为 0 到 8000)，每条边为整数列表 [u,v]，"
    "节点编号 0 到 n-1，允许重边和自环。初始保留所有边，按列表顺序逐条删边，每次仅删一条。"
    "返回每次删除后连通分量数的整数列表，孤立点也计入。要求 O((n+m) log(n+1)) 时间。",
]


def _spread(a):
    return sum(max(a[i:j]) - min(a[i:j]) for i in range(len(a)) for j in range(i + 1, len(a) + 1))


def _increasing(a):
    for length in range(len(a), 0, -1):
        count = sum(all(x < y for x, y in zip(seq, seq[1:])) for seq in combinations(a, length))
        if count:
            return count % 1000000007


def _rotation(s):
    return min(range(len(s)), key=lambda i: s[i:] + s[:i])


def _schedule(jobs):
    ordered = sorted(jobs)
    return max(
        sum(w for _, _, w in seq)
        for size in range(len(jobs) + 1)
        for seq in combinations(ordered, size)
        if all(x[1] <= y[0] for x, y in zip(seq, seq[1:]))
    )


def _distances(n, edges):
    dist = [[0 if u == v else n for v in range(n)] for u in range(n)]
    for u, v in edges:
        dist[u][v] = dist[v][u] = 1
    for mid in range(n):
        for u in range(n):
            for v in range(n):
                dist[u][v] = min(dist[u][v], dist[u][mid] + dist[mid][v])
    return list(map(sum, dist))


def _steps(grid, k):
    # Synchronous relaxation: cheapest obstacle count within a given step budget.
    m, n = len(grid), len(grid[0])
    cost = {(0, 0): 0}
    for t in range(m * n):
        if cost.get((m - 1, n - 1), k + 1) <= k:
            return t
        for (x, y), used in list(cost.items()):
            for p, q in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= p < m and 0 <= q < n:
                    new = used + grid[p][q]
                    if new < cost.get((p, q), k + 1):
                        cost[p, q] = new
    return -1


def _distance_rank(a, k):
    return sorted(abs(x - y) for x, y in combinations(a, 2))[k - 1]


def _palindrome(s):
    for i in range(len(s) + 1):
        t = s + s[:i][::-1]
        if t == t[::-1]:
            return t


def _score(a):
    padded = [1, *a, 1]
    return max(
        (x * padded[i] * padded[i + 2] + _score(a[:i] + a[i + 1 :]) for i, x in enumerate(a)),
        default=0,
    )


def _components(n, edges):
    result = []
    for cut in range(1, len(edges) + 1):
        groups = [{v} for v in range(n)]
        for u, v in edges[cut:]:
            merged = set()
            rest = []
            for group in groups:
                if u in group or v in group:
                    merged.update(group)
                else:
                    rest.append(group)
            groups = rest + [merged]
        result.append(len(groups))
    return result


_REFERENCES = (
    _spread,
    _increasing,
    _rotation,
    _schedule,
    _distances,
    _steps,
    _distance_rank,
    _palindrome,
    _score,
    _components,
)


def _fixed():
    return (
        [([],), ([0],), ([-(10**6), 10**6, 10**6, -(10**6)],), ([4, 2, 2, 3],)],
        [([3],), ([2, 2, 2],), ([1, 3, 5, 4, 7],), ([2, 1, 3, 2, 4],)],
        [("z",), ("aaaa",), ("baba",), ("cabab",), ("baaabaa",)],
        [([],), ([[0, 1, -5]],), ([[3, 5, 5], [0, 5, 8], [1, 3, 4], [1, 3, 4]],)],
        [(1, []), (2, [[1, 0]]), (5, [[0, 3], [1, 3], [3, 2], [2, 4]])],
        [([[0]], 0), ([[0, 1, 0]], 0), ([[0], [1], [0]], 1), ([[0, 1, 0], [1, 1, 1], [0, 1, 0]], 1)],
        [([-(10**9), 10**9], 1), ([2, 2, 2], 3), ([1, 1, 4, 8], 2), ([-5, 2, 3], 3)],
        [("",), ("a",), ("abba",), ("abac",), ("aabb",), ("abacba",)],
        [([],), ([100],), ([3, 1, 5, 8],), ([0, 2, 0, 3],), ([0, 0],)],
        [(5, []), (1, [[0, 0]]), (4, [[1, 0], [1, 1], [0, 1], [0, 2]])],
    )


def _sample(i, rng):
    n = rng.randint(2, 10)
    a = [rng.randint(-4, 4) for _ in range(n)]
    if i in (0, 1):
        return (a,)
    if i in (2, 7):
        return ("".join(rng.choices("abc", k=n)) * rng.randint(1, 3),)
    if i == 3:
        return ([[x, x + rng.randint(1, 5), rng.randint(-3, 10)] for x in map(abs, a)],)
    if i == 4:
        labels = rng.sample(range(n), n)
        edges = [[labels[x], labels[rng.randrange(x)]] for x in range(1, n)]
        rng.shuffle(edges)
        return n, edges
    if i == 5:
        width = rng.randint(1, 7)
        grid = [rng.choices([0, 1], k=width) for _ in range(n)]
        grid[0][0] = grid[-1][-1] = 0
        return grid, rng.randint(0, 4)
    if i == 6:
        return a, rng.randint(1, n * (n - 1) // 2)
    if i == 8:
        return (list(map(abs, a[:7])),)
    return n, [[rng.randrange(n), rng.randrange(n)] for _ in range(rng.randint(1, 20))]


def _structured(i, rng, small=False):
    if i == 0:
        n = 8 if small else 30000
        yield ([60 * j - 900000 for j in range(n)],), 60 * n * (n * n - 1) // 6
    elif i == 1:
        n = 3 if small else 7500
        yield ([j for j in range(n) for _ in range(4)],), pow(4, n, 1000000007)
    elif i == 2:
        n = 5 if small else 14999
        p = rng.randrange(n)
        yield (("a" * p + "z" + "a" * (n - p)) * 2,), p + 1
    elif i == 3:
        n = 3 if small else 6000
        jobs = []
        for x in range(0, 2 * n, 2):
            jobs.extend([[x, x + 1, 400000], [x + 1, x + 2, 600000], [x, x + 2, 999999]])
        rng.shuffle(jobs)
        yield (jobs,), n * 1000000
    elif i == 4:
        n = 9 if small else 8000
        edges = [[j, j + 1] for j in range(n - 1)]
        rng.shuffle(edges)
        yield (n, edges), [sum(d * (d + 1) // 2 for d in (j, n - 1 - j)) for j in range(n)]
    elif i == 5:
        # Alternating gates force a vertical crossing before each wall and after the last.
        m, walls = (4, 4) if small else (140, 70)
        for k in (0, 1 if small else 10):
            grid = [[0] * (2 * walls + 1) for _ in range(m)]
            for r, row in enumerate(grid):
                for w in range(walls):
                    row[2 * w + 1] = int(r != (0 if w % 2 else m - 1))
            # Skipping one gate can save two crossings. Skip the first k bottom gates.
            yield (grid, k), 2 * walls + max(1, walls + 1 - 2 * k) * (m - 1)
    elif i == 6:
        n = 8 if small else 30000
        a = [60000 * j - 900000000 for j in range(n)]
        rng.shuffle(a)
        d = n // 3
        yield (a, d * (2 * n - d - 1) // 2 + 1), 60000 * (d + 1)
    elif i == 7:
        n = 7 if small else 3999
        yield ("a" * n + "z",), "a" * n + "z" + "a" * n
    elif i == 8:
        n = 3 if small else 50
        x = rng.randint(2, 100)
        yield ([0, x] * n,), (n - 2) * x**3 + x**2 + x
    elif i == 9:
        n = 6 if small else 4001
        path = [[j, j + 1] for j in range(n - 1)]
        rng.shuffle(path)
        yield (n, path + [e[::-1] for e in reversed(path)]), [1] * (n - 1) + list(range(2, n + 1))


def examples(i, seed=1729, count=64):
    """Yield (argument tuple, expected value) for zero-based task i."""
    if not 0 <= i < len(TASKS) or not 0 <= count <= 1018:
        raise ValueError("invalid task or case count")
    rng = Random(seed + i)
    for args in _fixed()[i]:
        yield args, _REFERENCES[i](*args)
    for _ in range(count):
        args = _sample(i, rng)
        yield args, _REFERENCES[i](*args)
    yield from _structured(i, rng)
