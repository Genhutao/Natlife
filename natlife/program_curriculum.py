"""Handwritten training problems for generating standalone Python functions.

Each decorated function is also the reference implementation for its two
descriptions. Keep imports and helpers local so a solution is self-contained.
"""

from inspect import getsource, signature

_PROBLEMS = []


def _problem(family, cost, question, variant):
    def register(function):
        _PROBLEMS.append((family, cost, question, variant, function))
        return function

    return register


def samples():
    """Yield (Chinese instruction, runnable code, algorithm family) for training."""
    for family, cost, question, variant, function in _PROBLEMS:
        header = f"solve{signature(function)}"
        source = getsource(function)
        start = source.index(f"def {function.__name__}(")
        code = source[start:].replace(f"def {function.__name__}(", "def solve(", 1).rstrip()
        for task in (question, variant):
            yield (
                f"请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。"
                f"{task}要求{cost}。函数签名为 {header}。",
                code,
                family,
            )
            yield f"用 Python 3 编写 {header}。{task}请满足{cost}，只给代码。", code, family
            yield f"{task}请给出{cost}的 Python 3 实现，只返回函数 {header} 的代码。", code, family


@_problem(
    "monotone", "时间 O(n)",
    "给定整数数组 a。对每个 i，求以 i 为结尾、所有元素都不超过 a[i] 的最长连续段长度，依次返回列表。",
    "每天的读数记录在 a 中。按天返回向前能连续数到几天读数小于或等于当天，包含当天，遇到更高的就停。",
)
def left_spans(a):
    stack = []
    ans = []
    for i, x in enumerate(a):
        while stack and a[stack[-1]] <= x:
            stack.pop()
        ans.append(i - stack[-1] if stack else i + 1)
        stack.append(i)
    return ans


@_problem(
    "monotone", "时间 O(n)",
    "给定首尾相接的整数数组 a，返回各位置向右走到第一个严格更大元素所需的步数列表，找不到填 -1。",
    "一圈人的身高按顺时针存于 a。每人顺时针数到第一位比自己高的人要走几步？按原次序返回，整圈无人更高记 -1。",
)
def circular_wait(a):
    n = len(a)
    ans = [-1] * n
    stack = []
    for i in range(2 * n):
        while stack and a[stack[-1]] < a[i % n]:
            j = stack.pop()
            ans[j] = i - j
        if i < n:
            stack.append(i)
    return ans


@_problem(
    "monotone", "时间 O(n)",
    "给出可含重复值和负数的整数数组 a，求所有非空连续子数组的最小值之和，不取模。",
    "在整数序列 a 中枚举每一对起止下标 l<=r，累加 a[l:r+1] 里的最小元素。返回精确总和，空数组返回 0。",
)
def sum_minima(a):
    stack = []
    total = ending = 0
    for x in a:
        count = 1
        while stack and stack[-1][0] >= x:
            value, size = stack.pop()
            ending -= value * size
            count += size
        stack.append((x, count))
        ending += x * count
        total += ending
    return total


@_problem(
    "monotone", "时间 O(n)",
    "整数数组 a 和非负整数 k 给定，求最大值与最小值之差不超过 k 的最长连续子数组长度。空数组返回 0。",
    "测量数据 a 中，同一段内任意两次读数之差的绝对值都必须至多为 k，k>=0。最多能保留多长的连续记录？无数据时为 0。",
)
def bounded_spread(a, k):
    from collections import deque
    low, high = deque(), deque()
    left = best = 0
    for i, x in enumerate(a):
        while low and a[low[-1]] >= x:
            low.pop()
        while high and a[high[-1]] <= x:
            high.pop()
        low.append(i)
        high.append(i)
        while a[high[0]] - a[low[0]] > k:
            if low[0] == left:
                low.popleft()
            if high[0] == left:
                high.popleft()
            left += 1
        best = max(best, i - left + 1)
    return best


@_problem(
    "monotone", "时间 O(n)",
    "给定整数数组 a 和 k，0<=k<=len(a)，按原顺序选 k 项组成字典序最小的子序列，返回列表。",
    "从列表 a 中恰好删掉 len(a)-k 个整数，剩下的项不许换位。按列表字典序比较，返回最小结果，允许 k 为 0。",
)
def smallest_subsequence(a, k):
    spare = len(a) - k
    stack = []
    for x in a:
        while spare and stack and stack[-1] > x:
            stack.pop()
            spare -= 1
        stack.append(x)
    return stack[:k]


@_problem(
    "offline", "时间 O((n+q) log(n+q))",
    "整数数组 a 有 n 项，queries 包含 q 对合法的零基闭区间 (l,r)。依次返回各区间内不同整数的个数。",
    "商品编号按位置存入 a。对 queries 中每一对从 0 开始的端点 (l,r)，统计 a[l:r+1] 有几种编号，按提问次序返回列表。",
)
def range_distinct(a, queries):
    n = len(a)
    bit = [0] * (n + 1)

    def add(i, v):
        while i <= n:
            bit[i] += v
            i += i & -i

    def prefix(i):
        s = 0
        while i:
            s += bit[i]
            i -= i & -i
        return s

    last = {}
    ans = [0] * len(queries)
    i = 0
    for j, (l, r) in sorted(enumerate(queries), key=lambda t: t[1][1]):
        while i <= r:
            x = a[i]
            if x in last:
                add(last[x], -1)
            last[x] = i + 1
            add(i + 1, 1)
            i += 1
        ans[j] = prefix(r + 1) - prefix(l)
    return ans


@_problem(
    "offline", "时间 O((n+q) log(n+q))",
    "给定 n 个整数 a 和 q 个查询 queries，每项为 (l,r,x)。返回每个零基闭区间 [l,r] 中不大于 x 的元素个数，保持查询顺序。",
    "温度记录为数组 a。对 queries 中的 (l,r,x)，数一数 a[l:r+1] 有多少天温度至多为 x，重复温度分别计数，依次输出列表。",
)
def range_leq(a, queries):
    n = len(a)
    bit = [0] * (n + 1)

    def prefix(i):
        count = 0
        while i:
            count += bit[i]
            i -= i & -i
        return count

    items = sorted((x, i) for i, x in enumerate(a, 1))
    ans = [0] * len(queries)
    p = 0
    for j, (l, r, x) in sorted(enumerate(queries), key=lambda t: t[1][2]):
        while p < n and items[p][0] <= x:
            i = items[p][1]
            while i <= n:
                bit[i] += 1
                i += i & -i
            p += 1
        ans[j] = prefix(r + 1) - prefix(l)
    return ans


@_problem(
    "offline", "时间 O((n+q) log(n+q))",
    "给定 n 个二维整点 points 和 q 个查询点 queries。对每个 (x,y) 统计满足 u<=x 且 v<=y 的点 (u,v) 个数，重复点分别计，依次返回。",
    "货物的重量和体积组成 points 中的二元组。对 queries 中每对重量、体积上限，统计同时未超两项上限的货物数，按查询原序返回。",
)
def point_counts(points, queries):
    from bisect import bisect_left, bisect_right
    ys = sorted(y for x, y in points)
    bit = [0] * (len(ys) + 1)
    data = sorted(points)
    ans = [0] * len(queries)
    p = 0
    for j, (x, y) in sorted(enumerate(queries), key=lambda t: t[1][0]):
        while p < len(data) and data[p][0] <= x:
            i = bisect_left(ys, data[p][1]) + 1
            while i < len(bit):
                bit[i] += 1
                i += i & -i
            p += 1
        i = bisect_right(ys, y)
        while i:
            ans[j] += bit[i]
            i -= i & -i
    return ans


@_problem(
    "offline", "时间 O((n+q) log(n+q))",
    "给出 n 个整数闭区间 intervals 和 q 个整数 points。对每个点返回覆盖它的最短区间的整数点数，无覆盖填 -1，按原序返回。",
    "每张票的可用日期是 intervals 中的 [l,r]，共 r-l+1 天。按 points 的日期顺序，列出当日可用票中最短的有效天数，没有可用票记 -1。",
)
def shortest_cover(intervals, points):
    from heapq import heappop, heappush
    ranges = sorted(intervals)
    ans = [-1] * len(points)
    heap = []
    i = 0
    for x, j in sorted((x, j) for j, x in enumerate(points)):
        while i < len(ranges) and ranges[i][0] <= x:
            l, r = ranges[i]
            heappush(heap, (r - l + 1, r))
            i += 1
        while heap and heap[0][1] < x:
            heappop(heap)
        if heap:
            ans[j] = heap[0][0]
    return ans


@_problem(
    "offline", "时间 O((n+m+q) log(n+m+q))",
    "无向图有 n 个点 0 到 n-1，edges 含 m 条边 (u,v,w)。对 queries 中 q 项 (s,t)，依次返回仅走权重<=t 的边从 s 可达的点数，包含自己。",
    "n 个站点从 0 编号，双向线路 edges 的每一项 (u,v,w) 表示第 w 天起通车。对 queries 中的 (s,t) 求第 t 天从 s 能到的站数，算上起点，按原序返回列表。",
)
def component_sizes(n, edges, queries):
    parent = list(range(n))
    size = [1] * n

    def find(u):
        while u != parent[u]:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    links = sorted(edges, key=lambda e: e[2])
    ans = [0] * len(queries)
    i = 0
    for j, (s, t) in sorted(enumerate(queries), key=lambda x: x[1][1]):
        while i < len(links) and links[i][2] <= t:
            u, v, _ = links[i]
            u, v = find(u), find(v)
            if u != v:
                if size[u] < size[v]:
                    u, v = v, u
                parent[v] = u
                size[u] += size[v]
            i += 1
        ans[j] = size[find(s)]
    return ans


@_problem(
    "binary_search", "时间 O(n log n + n log(D+2))，D 为最大与最小坐标之差",
    "给定整数坐标列表 a 和 2<=k<=len(a)，选择 k 个不同下标，使所选坐标两两距离的最小值最大。返回该值，允许坐标重复。",
    "在一条直线上有若干候选点 a，每个点至多放一台设备，位置可以重合。要放 k 台，k 在 2 和点数之间，最近的两台最远能相隔多少？",
)
def max_spacing(a, k):
    b = sorted(a)
    lo, hi = 0, b[-1] - b[0] + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        last = b[0]
        count = 1
        for x in b[1:]:
            if x - last >= mid:
                last = x
                count += 1
        if count >= k:
            lo = mid
        else:
            hi = mid
    return lo


@_problem(
    "binary_search", "时间 O(n log(D+2))，D 为最晚开放日",
    "非空数组 a 记录每朵花开放的正整数日期。每束必须用连续 k 朵已开放的花，每朵只能用一次。求做满 m 束的最早日期，不可能返回 -1，m,k 为正整数。",
    "一排位置从 a[i] 当天起可用，a 为非空正整数列表。要同时划出 m 组互不重叠的连续 k 个可用位置，m,k 均为正。最早是哪天？无法安排返回 -1。",
)
def ready_groups(a, m, k):
    if m * k > len(a):
        return -1
    lo, hi = min(a), max(a)
    while lo < hi:
        day = (lo + hi) // 2
        run = groups = 0
        for x in a:
            run = run + 1 if x <= day else 0
            if run == k:
                groups += 1
                run = 0
        if groups >= m:
            hi = day
        else:
            lo = day + 1
    return lo


@_problem(
    "binary_search", "时间 O(n log(k*min(a)+2))",
    "非空正整数列表 a 中每项是一台机器完成一件产品的用时。机器从 0 时刻同时连续生产，求累计至少 k 件的最早时间，k>=0。",
    "有 n 个独立报时器，第 i 个从第 a[i] 秒开始，每隔 a[i] 秒响一次。a 非空且均为正整数。求第 k 声出现的秒数，同时响分别计，k 为 0 时返回 0。",
)
def production_time(a, k):
    lo, hi = 0, min(a) * k
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(mid // x for x in a) >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo


@_problem(
    "binary_search", "时间 O((m+n) log(D+2))，D 为矩阵元素极差",
    "给定每行每列均非降序的 m 行 n 列整数矩阵 a 和合法的 k，返回整个矩阵中第 k 小的数，从 1 计，保留重复值。",
    "整数表 a 从左到右、从上到下都不降。把全部格子按值从小到大排名，同值也占多个名次。求第 k 名的值，1<=k<=格子总数。",
)
def matrix_rank(a, k):
    lo, hi = a[0][0], a[-1][-1]
    while lo < hi:
        mid = (lo + hi) // 2
        col = len(a[0]) - 1
        count = 0
        for row in a:
            while col >= 0 and row[col] > mid:
                col -= 1
            count += col + 1
        if count >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo


@_problem(
    "binary_search", "时间 O(n log n + n log(D+2))，D 为数组极差",
    "给定 n 个整数 a，取所有 i<j 对应的绝对差 |a[i]-a[j]|。返回从小到大的第 k 项，重复保留，1<=k<=n*(n-1)//2。",
    "直线上点的坐标 a 可以重复。每两个不同编号的点产生一段距离，相同距离分别计数。k 从 1 开始且合法，求第 k 短的距离。",
)
def pair_rank(a, k):
    b = sorted(a)
    lo, hi = 0, b[-1] - b[0]
    while lo < hi:
        mid = (lo + hi) // 2
        left = count = 0
        for right, x in enumerate(b):
            while x - b[left] > mid:
                left += 1
            count += right - left
        if count >= k:
            hi = mid
        else:
            lo = mid + 1
    return lo


@_problem(
    "graph", "时间 O(n+m)",
    "n 门课编号从 0 开始，耗时列表为 times，edges 含 m 对先修关系 (u,v)，u 完成后才能上 v。可并行，求全部修完的最短时间，有环返回 -1。",
    "作业 i 需 times[i] 天，edges 中 (u,v) 表示 v 需等待 u 结束。人手不限，从时刻 0 开始，返回最早完工时刻，无作业返回 0，有循环依赖返回 -1。",
)
def finish_time(times, edges):
    from collections import deque
    n = len(times)
    out = [[] for _ in times]
    degree = [0] * n
    for u, v in edges:
        out[u].append(v)
        degree[v] += 1
    q = deque(i for i in range(n) if degree[i] == 0)
    end = list(times)
    while q:
        u = q.popleft()
        for v in out[u]:
            end[v] = max(end[v], end[u] + times[v])
            degree[v] -= 1
            if not degree[v]:
                q.append(v)
    return -1 if any(degree) else max(end, default=0)


@_problem(
    "graph", "时间 O(n+m)",
    "给出 n 点 m 边有向图的出边邻接表 g，编号从 0 开始。返回无法到达任何有向环的点的升序列表。",
    "从状态 i 可转到 g[i] 中任一编号，直到无路可走。哪些起点保证无论如何选择都会在有限步内停止？按下标升序返回列表。",
)
def terminating_nodes(g):
    back = [[] for _ in g]
    degree = list(map(len, g))
    for u, row in enumerate(g):
        for v in row:
            back[v].append(u)
    stack = [i for i, d in enumerate(degree) if not d]
    while stack:
        for u in back[stack.pop()]:
            degree[u] -= 1
            if not degree[u]:
                stack.append(u)
    return [i for i, d in enumerate(degree) if not d]


@_problem(
    "graph", "时间 O(n+m)",
    "无向图有 n 个点 0 到 n-1 和 m 条边 edges，每条为 (u,v)。判断能否给每点染两种颜色之一，使每条边的两端异色，返回布尔值。",
    "n 人从 0 编号，edges 中的两人必须分在不同组。最多分两组，是否可满足全部约束？返回 True 或 False，允许有人没有约束。",
)
def two_groups(n, edges):
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    color = [0] * n
    for s in range(n):
        if color[s]:
            continue
        color[s] = 1
        stack = [s]
        while stack:
            u = stack.pop()
            for v in g[u]:
                if color[v] == color[u]:
                    return False
                if not color[v]:
                    color[v] = -color[u]
                    stack.append(v)
    return True


@_problem(
    "graph", "时间 O((n+m) log(n+m+2))",
    "n 个点编号从 0 开始，有向边 edges 含 m 项 (u,v,w)，权重 w 非负。按编号返回起点 s 到各点的最短距离，不可达填 -1。",
    "n 个车站编号为 0 到 n-1。edges 中每项 (u,v,w) 是一条从 u 到 v 耗时 w 的单向线路，耗时非负。求从 s 出发到各站的最短用时列表，无法抵达记 -1。",
)
def travel_times(n, edges, s):
    from heapq import heappop, heappush
    g = [[] for _ in range(n)]
    for u, v, w in edges:
        g[u].append((v, w))
    dist = [-1] * n
    heap = [(0, s)]
    while heap:
        d, u = heappop(heap)
        if dist[u] != -1:
            continue
        dist[u] = d
        for v, w in g[u]:
            if dist[v] == -1:
                heappush(heap, (d + w, v))
    return dist


@_problem(
    "graph", "时间 O(n)",
    "n>=1 的无权树有边集 edges，点编号 0 到 n-1，边为无向对 (u,v)。按编号返回每点到所有点的距离和。",
    "n 座房屋从 0 编号，edges 是连接成一棵树的双向道路，每条长 1。依次把各房屋当作集合点，返回每次所有人走到集合点的路程总和列表，每房一人。",
)
def tree_totals(n, edges):
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
        g[v].append(u)
    parent = [-1] * n
    order = [0]
    for u in order:
        for v in g[u]:
            if v != parent[u]:
                order.append(v)
                parent[v] = u
    size = [1] * n
    ans = [0] * n
    for v in reversed(order[1:]):
        size[parent[v]] += size[v]
        ans[0] += size[v]
    for v in order[1:]:
        ans[v] = ans[parent[v]] + n - 2 * size[v]
    return ans


@_problem(
    "sequence", "时间 O(n log(n+2))",
    "给定整数数组 a，依次返回以每个位置为末项的最长非降子序列长度。",
    "台阶高度为 a，可跳过任意项但不能后退或下降，等高可走。对每个位置求最后踩在此处时最多能踩几级，包含本级，按原序返回列表。",
)
def ending_lengths(a):
    from bisect import bisect_right
    ends = []
    ans = []
    for x in a:
        i = bisect_right(ends, x)
        if i == len(ends):
            ends.append(x)
        else:
            ends[i] = x
        ans.append(i + 1)
    return ans


@_problem(
    "sequence", "时间 O(n)，额外空间 O(1)",
    "给出整数数组 a，求长度至少为 3 的等差连续子数组个数，允许负公差和零公差。",
    "一串读数 a 中，相邻差保持不变且至少含三个读数的连续段有多少个？按起止下标区分，允许重叠。",
)
def arithmetic_runs(a):
    total = ending = 0
    for i in range(2, len(a)):
        if a[i] - a[i - 1] == a[i - 1] - a[i - 2]:
            ending += 1
            total += ending
        else:
            ending = 0
    return total


@_problem(
    "sequence", "时间 O(n)，额外空间 O(1)",
    "给定整数数组 a，求只需排序一个连续段就能让全数组非降的最短段长，已有序返回 0。",
    "队列 a 要从小到大排列，允许相等。只能重新排列一段连续位置，最少需要动多长的一段？无需变动返回 0。",
)
def repair_length(a):
    left, right = len(a), -1
    low, high = float('inf'), float('-inf')
    for i, x in enumerate(a):
        if x < high:
            right = i
        high = max(high, x)
    for i in range(len(a) - 1, -1, -1):
        if a[i] > low:
            left = i
        low = min(low, a[i])
    return max(0, right - left + 1)


@_problem(
    "sequence", "时间 O(n)，额外空间 O(1)",
    "给定非空整数列表 a，返回所有非空连续子数组乘积的最大值。",
    "整数因子排成一行 a，可能有零和负数。必须选连续的至少一项相乘，最多得到多少？保证 a 非空。",
)
def largest_product(a):
    high = low = best = a[0]
    for i in range(1, len(a)):
        x = a[i]
        high, low = max(x, high*x, low*x), min(x, high*x, low*x)
        best = max(high, best)
    return best


@_problem(
    "sequence", "时间 O(n)",
    "给定只含 0 和 1 的数组 a，返回两种值个数相等的最长连续子数组长度，无解返回 0。",
    "两种事件各用 0、1 记录在列表 a 中。求包含同样多两类事件的最长连续记录的长度，允许空段。",
)
def balanced_run(a):
    first = {0: -1}
    diff = best = 0
    for i, x in enumerate(a):
        diff += 1 if x else -1
        first.setdefault(diff, i)
        best = max(best, i - first[diff])
    return best


@_problem(
    "bitmask_dp", "时间 O(n*2^n)",
    "给定 n 阶整数代价矩阵 a，求在每行每列都恰好选一个格子的条件下，所选数字之和的最小值。",
    "n 个工人分配 n 项任务，每人一项且互不重复。a[i][j] 是第 i 人做第 j 项的费用，可为负，求最低总费用。",
)
def assign_cost(a):
    n = len(a)
    dp = [float('inf')] * (1 << n)
    dp[0] = 0
    for mask in range(1, len(dp)):
        row = a[mask.bit_count() - 1]
        for j in range(n):
            bit = 1 << j
            if mask & bit:
                dp[mask] = min(dp[mask], dp[mask ^ bit] + row[j])
    return dp[-1]


@_problem(
    "bitmask_dp", "时间 O(n*2^n)",
    "给出 n 件物品的正整数重量列表 a 和单箱容量 k，每件重量不超过 k，求装完最少需要多少箱，不可拆分。",
    "电梯每趟最多载重 k，n 人体重为 a，均为不超过 k 的正整数，可自由分组，求全部运走的最少趟数，没人返回 0。",
)
def min_trips(a, k):
    dp = [(0, 0)]
    for mask in range(1, 1 << len(a)):
        best = (len(a) + 1, 0)
        for j, w in enumerate(a):
            bit = 1 << j
            if mask & bit:
                count, load = dp[mask ^ bit]
                if count and load + w <= k:
                    choice = (count, load + w)
                else:
                    choice = (count + 1, w)
                best = min(best, choice)
        dp.append(best)
    return dp[-1][0]


@_problem(
    "bitmask_dp", "时间 O(n²*2^n)",
    "给定 n>=1 的有向完全图代价矩阵 a，从 0 出发不重复访问所有点，不必回起点，求路径最小费用。",
    "n 座城编号从 0 开始，a[i][j] 表示从 i 到 j 的直达费用。起点固定为 0，其余城市各走一次后结束。求最便宜行程的总费用。",
)
def visit_all(a):
    n = len(a)
    dp = [[float('inf')] * n for _ in range(1 << n)]
    dp[1][0] = 0
    for mask in range(1, 1 << n, 2):
        for i, cost in enumerate(dp[mask]):
            if cost == float('inf'):
                continue
            for j, w in enumerate(a[i]):
                bit = 1 << j
                if not mask & bit:
                    row = dp[mask | bit]
                    row[j] = min(row[j], cost + w)
    return min(dp[-1])


@_problem(
    "bitmask_dp", "时间 O(n*2^n+m)",
    "有 n 个顶点和 m 条无向边 edges，每边为 (u,v)，编号从 0 开始，无自环。返回不含相邻点的点集总数，算上空集。",
    "从编号为 0 到 n-1 的候选人中任选若干人，edges 里每对不同编号不能同时入选。允许无人入选，问有多少种名单？不计顺序。",
)
def independent_sets(n, edges):
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    counts = [1]
    for mask in range(1, 1 << n):
        bit = mask & -mask
        rest = mask ^ bit
        neighbors = adj[bit.bit_length() - 1]
        counts.append(counts[rest] + counts[rest & ~neighbors])
    return counts[-1]


@_problem(
    "bitmask_dp", "时间 O(n*2^n+m)",
    "给定 n 点有向图和 m 条边 edges，点从 0 编号。返回拓扑排序方案数，有环为 0，空图为 1。",
    "将编号为 0 到 n-1 的任务逐一执行，edges 中的 (u,v) 指 u 必须先于 v。总共有几种合法的完整执行顺序？空序列算一种。",
)
def order_count(n, edges):
    need = [0] * n
    for u, v in edges:
        need[v] |= 1 << u
    dp = [0] * (1 << n)
    dp[0] = 1
    for mask, ways in enumerate(dp):
        for j, pre in enumerate(need):
            bit = 1 << j
            if not mask & bit and mask & pre == pre:
                dp[mask | bit] += ways
    return dp[-1]


@_problem(
    "string", "时间 O(n)",
    "给定长度为 n 的字符串 s，按下标返回每个后缀与原串的最长公共前缀长度，包含原串本身，不含空后缀。",
    "对 s 的每个位置 i 从头比较 s[i:] 与 s，统计第一次不同或一方结束前匹配的字符数，按 i 从 0 到 len(s)-1 返回列表。",
)
def suffix_matches(s):
    n = len(s)
    if not n:
        return []
    z = [n] + [0] * (n - 1)
    l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z


@_problem(
    "string", "时间 O(n)",
    "给定非空字符串 s，求能通过重复整数次得到 s 的最短非空串的长度。",
    "把非空文本 s 切成若干完全相同的连续块，允许只切成一块，不许剩余字符，返回最小块长。",
)
def block_length(s):
    n = len(s)
    prefix = [0] * n
    j = 0
    for i in range(1, n):
        while j and s[i] != s[j]:
            j = prefix[j - 1]
        if s[i] == s[j]:
            j += 1
        prefix[i] = j
    size = n - j
    return size if n % size == 0 else n


@_problem(
    "string", "时间 O(n²)，额外空间 O(1)",
    "给定字符串 s，统计回文非空子串的出现次数，相同内容的不同位置分别计数。",
    "在文本 s 中选择一段非空连续字符，使正读和倒读相同，问起止下标有多少种选法？",
)
def palindrome_count(s):
    total = 0
    for i in range(len(s)):
        for gap in (0, 1):
            l, r = i, i + gap
            while l >= 0 and r < len(s) and s[l] == s[r]:
                total += 1
                l -= 1
                r += 1
    return total


@_problem(
    "string", "时间 O(n)，结果对 1000000007 取模",
    "给出字符串 s，统计按内容去重后的非空子序列总数。",
    "允许从 s 中删除任意个字符而不改变剩余字符顺序，最多能产生多少种不同的非空字符串？",
)
def unique_subsequences(s):
    total = 1
    last = {}
    for c in s:
        old = total
        total = (2 * total - last.get(c, 0)) % 1000000007
        last[c] = old
    return (total - 1) % 1000000007


@_problem(
    "string", "时间 O(n+m)",
    "文本 s 长 n，非空模式串 p 长 m，返回 p 在 s 中所有完全匹配的零基起点升序列表，包含重叠出现。",
    "在字符串 s 里找连续出现的字面串 p，p 非空且没有特殊符号规则。列出每次出现的起始下标，从 0 开始按升序返回，允许重叠。",
)
def exact_matches(s, p):
    fail = [0] * len(p)
    j = 0
    for i in range(1, len(p)):
        while j and p[i] != p[j]:
            j = fail[j - 1]
        if p[i] == p[j]:
            j += 1
        fail[i] = j
    ans = []
    j = 0
    for i, c in enumerate(s):
        while j and c != p[j]:
            j = fail[j - 1]
        if c == p[j]:
            j += 1
        if j == len(p):
            ans.append(i + 1 - j)
            j = fail[j - 1]
    return ans


@_problem(
    "search", "时间 O(n*n!)",
    "给定正整数 n，求在 n 行 n 列棋盘放 n 个互不攻击的皇后的方案数，不合并对称解。",
    "在 n 阶方阵中选 n 个格子，任何两格都不同列、不同行且不在同一条斜线上，返回选法总数，旋转或翻转后位置变化算新方案。",
)
def queens(n):
    def visit(i, cols, left, right):
        if i == n:
            return 1
        count = 0
        for j in range(n):
            bit = 1 << j
            if not (cols | left | right) & bit:
                count += visit(i + 1, cols | bit, (left | bit) << 1, (right | bit) >> 1)
        return count

    return visit(0, 0, 0, 0)


@_problem(
    "search", "时间 O(n²*2^n)，n 为字符串长度",
    "将字符串 s 完整切成若干非空回文串，返回所有切法，每项是各段组成的列表。按各段长度序列的字典序升序排列，空串返回 [[]]。",
    "文本 s 要分段，每段正反读都相同且不能为空。枚举所有分段列表，第一段越短越靠前，相同再比下一段，空文本恰有一种空切法。",
)
def palindrome_parts(s):
    ans = []
    path = []

    def visit(i):
        if i == len(s):
            ans.append(path.copy())
            return
        for j in range(i + 1, len(s) + 1):
            part = s[i:j]
            if part == part[::-1]:
                path.append(part)
                visit(j)
                path.pop()

    visit(0)
    return ans


@_problem(
    "search", "时间 O(n*2^n)",
    "给定正整数数组 a 和正整数 k，每个位置最多取一次，列出元素和为 k 的所有非降列表，内容去重后按字典序升序返回。",
    "从面值 a 的 n 枚硬币中选择一些恰好凑成正整数 k，每枚只能用一次。每种方案按面值升序列出，相同面值序列只算一次，结果按字典序排列。",
)
def sum_choices(a, k):
    b = sorted(a)
    ans = []
    path = []

    def visit(start, rest):
        if not rest:
            ans.append(path.copy())
            return
        for i in range(start, len(b)):
            if b[i] > rest:
                break
            if i > start and b[i] == b[i - 1]:
                continue
            path.append(b[i])
            visit(i + 1, rest - b[i])
            path.pop()

    visit(0, k)
    return ans


@_problem(
    "search", "时间 O(m*n)",
    "给定非空 m 行 n 列 01 矩阵 g，起点左上角和终点右下角均为 0。每步走到四邻格，全程最多经过一个 1，求最少步数，不可达返回 -1。",
    "迷宫 g 中 0 为路，1 为墙。从左上走到右下，可上下左右移动并最多穿过一格墙。两端均是路，返回最短移动次数，无法到达记 -1。",
)
def one_wall(g):
    from collections import deque
    m, n = len(g), len(g[0])
    q = deque([(0, 0, 0, 0)])
    seen = {(0, 0, 0)}
    while q:
        i, j, used, d = q.popleft()
        if (i, j) == (m - 1, n - 1):
            return d
        for x, y in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
            if 0 <= x < m and 0 <= y < n:
                state = (x, y, used + g[x][y])
                if state[2] <= 1 and state not in seen:
                    seen.add(state)
                    q.append((*state, d + 1))
    return -1


@_problem(
    "search", "时间 O(n)",
    "给定非负整数数组 a 和合法起点 s，从 i 可跳到 i+a[i] 或 i-a[i]，不得越界。求到达任意零值位置的最少跳数，无法到达返回 -1。",
    "从下标 s 出发，每次必须按当前位置的非负数值向左或向右跳等长距离，落点必须在列表 a 内。几跳能最早停在 0 上？起点为零返回 0，无解返回 -1。",
)
def jumps_to_zero(a, s):
    from collections import deque
    q = deque([(s, 0)])
    seen = {s}
    while q:
        i, d = q.popleft()
        if not a[i]:
            return d
        for j in (i - a[i], i + a[i]):
            if 0 <= j < len(a) and j not in seen:
                seen.add(j)
                q.append((j, d + 1))
    return -1
