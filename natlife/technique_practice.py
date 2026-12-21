"""Independent Chinese exercises with hand-worked cases for an isolated judge.

Programs are stored as text. Training sees only statements and source strings.
"""

from copy import deepcopy

_TASKS = (
    (
        "technique_residual_flow",
        (
            "有 n 个结点，编号 0 到 n-1，n 至少为 2。有向边 edges 中每条 [u,v,c] 容量为非负整数 c，可以有平行边。求从 0 到 n-1 的最大流量。",
            "水站编号从 0 起，共 n 个，首站和末站不同。edges 记录单向管道 [起点,终点,非负整数限流量]，同方向可有多根管。除首末站外进出流量相等，求首站最多能给末站送多少水。",
            "输入 n 和列表 edges。把每个 [u,v,c] 看成能单独传送最多 c 个单位的单向通道，c 是非负整数。中间不许积压，从顶点 0 向另一顶点 n-1 最多传多少个单位？下标从 0 起。",
        ),
        """def solve(n, edges):
    cap = [[0] * n for _ in range(n)]
    for u, v, c in edges:
        cap[u][v] += c
    total = 0
    while True:
        prev = [-1] * n
        prev[0] = 0
        q = [0]
        for u in q:
            for v, c in enumerate(cap[u]):
                if c and prev[v] < 0:
                    prev[v] = u
                    q.append(v)
        if prev[-1] < 0:
            return total
        v = n - 1
        take = cap[prev[v]][v]
        while v:
            u = prev[v]
            take = min(take, cap[u][v])
            v = u
        total += take
        v = n - 1
        while v:
            u = prev[v]
            cap[u][v] -= take
            cap[v][u] += take
            v = u""",
        [
            ([2, []], 0),
            ([2, [[0, 1, 3], [0, 1, 4], [1, 0, 9]]], 7),
            ([3, [[0, 1, 8], [1, 2, 0]]], 0),
            ([3, [[0, 2, 6], [0, 1, 5], [1, 2, 4]]], 10),
            ([4, [[0, 1, 2], [0, 2, 7], [2, 1, 3], [1, 3, 9], [2, 3, 1]]], 6),
            ([4, [[0, 1, 9], [1, 2, 8], [2, 1, 7], [2, 3, 2]]], 2),
            ([6, [[0, 1, 1], [0, 2, 1], [1, 3, 1], [1, 4, 1], [2, 3, 1], [3, 5, 1], [4, 5, 1]]], 2),
        ],
    ),
    (
        "technique_two_camps",
        (
            "给 n 个从 0 编号的人划分阵营，每人只能选两边之一。要求按 rules 中 [u,v,b] 的顺序加入，b=0 表示同边，1 表示异边。返回首次无法同时满足的规则序号，从 1 数，始终可行返回 0。",
            "有 n 个开关 0..n-1，状态是 0 或 1。依次得到 rules，每项 [u,v,b] 表示两开关状态异或为 b。到第几条观测首次自相矛盾？从 1 开始报数，无矛盾给 0。",
            "输入 n 和约束列表 rules，把 0 到 n-1 着两色。[u,v,1] 要求两点颜色不同，[u,v,0] 要求相同。找最短的不可行前缀，返回长度。没有这样的前缀返回 0。",
        ),
        """def solve(n, rules):
    parent = list(range(n))
    size = [1] * n
    diff = [0] * n
    def find(x):
        if x != parent[x]:
            p = parent[x]
            parent[x] = find(p)
            diff[x] ^= diff[p]
        return parent[x]
    for i, (u, v, b) in enumerate(rules, 1):
        a, c = find(u), find(v)
        gap = diff[u] ^ diff[v] ^ b
        if a == c:
            if gap:
                return i
        else:
            if size[a] > size[c]:
                a, c = c, a
            parent[a] = c
            size[c] += size[a]
            diff[a] = gap
    return 0""",
        [
            ([1, []], 0),
            ([2, [[0, 0, 1]]], 1),
            ([2, [[0, 0, 0], [1, 0, 0], [0, 1, 1]]], 3),
            ([3, [[0, 1, 1], [2, 1, 1], [2, 0, 0]]], 0),
            ([3, [[0, 1, 1], [2, 1, 1], [2, 0, 1]]], 3),
            ([4, [[0, 1, 0], [2, 3, 1], [1, 2, 1], [0, 3, 0], [0, 3, 1]]], 5),
            ([5, [[1, 4, 1], [1, 2, 0], [3, 2, 1], [4, 3, 0], [2, 0, 0]]], 0),
        ],
    ),
    (
        "technique_disappearing_nodes",
        (
            "无向图有 n 个点，编号 0 到 n-1，边表 edges 每项 [u,v]。order 是全体点的排列。按此顺序逐点删除并删其关联边，按时间顺序返回每次删除后剩余图的连通分量个数。",
            "电站 0..n-1 之间有双向线路 edges。它们要按排列 order 依次停用，停用的站点不再转发。求每天停用一站后还能工作的站点分成几张独立电网，返回列表。",
            "一批 n 个从零编号的房间通过 edges 里的无向门 [u,v] 相连。order 列出了每个房间封闭的先后次序。每封掉一个房间，记下未封房间之间的连通块数量，最后返回全部记录。",
        ),
        """def solve(n, edges, order):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent = list(range(n))
    active = [False] * n
    size = [1] * n
    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ans = []
    count = 0
    for u in reversed(order):
        ans.append(count)
        count += 1
        active[u] = True
        for v in adj[u]:
            if active[v]:
                a, b = find(u), find(v)
                if a != b:
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    count -= 1
    return ans[::-1]""",
        [
            ([0, [], []], []),
            ([1, [], [0]], [0]),
            ([3, [], [0, 2, 1]], [2, 1, 0]),
            ([3, [[0, 1], [1, 2]], [1, 2, 0]], [2, 1, 0]),
            ([3, [[0, 1], [1, 2], [0, 2]], [1, 0, 2]], [1, 1, 0]),
            ([5, [[0, 1], [0, 2], [0, 3], [0, 4]], [3, 0, 4, 2, 1]], [1, 3, 2, 1, 0]),
            ([4, [[0, 1], [0, 1], [2, 3]], [3, 1, 2, 0]], [2, 2, 1, 0]),
        ],
    ),
    (
        "technique_dag_reachability",
        (
            "有向无环图有 n 个点 0..n-1，edges 中 [u,v] 表示 u 指向 v。对每个起点，求经至少一条边可以到达的不同顶点数，按点编号返回列表。可以用位集。",
            "n 个零件从 0 开始编号，edges 中 [u,v] 代表零件 u 依赖 v，没有循环依赖。每个零件直接和间接依赖的其他零件共几种？多条依赖链上的同一零件只算一次，按编号输出数组。",
            "转发关系 edges 构成没有环的有向图，用户总数为 n，编号从 0 起，[u,v] 表示 u 发给 v。每人都继续发给所有下游。若各自独立发起一次，分别能触达多少位其他用户？按发起人编号返回列表。",
        ),
        """def solve(n, edges):
    from collections import deque
    prev = [[] for _ in range(n)]
    count = [0] * n
    for u, v in edges:
        prev[v].append(u)
        count[u] += 1
    q = deque(i for i in range(n) if count[i] == 0)
    reachable = [0] * n
    while q:
        v = q.popleft()
        mask = reachable[v] | (1 << v)
        for u in prev[v]:
            reachable[u] |= mask
            count[u] -= 1
            if count[u] == 0:
                q.append(u)
    return [x.bit_count() for x in reachable]""",
        [
            ([0, []], []),
            ([3, []], [0, 0, 0]),
            ([3, [[2, 0], [0, 1]]], [1, 0, 2]),
            ([4, [[0, 1], [0, 2], [1, 3], [2, 3]]], [3, 1, 1, 0]),
            ([4, [[0, 3], [0, 3], [1, 3]]], [1, 1, 0, 0]),
            ([5, [[4, 3], [3, 2], [2, 0], [2, 1], [4, 0]]], [0, 0, 2, 3, 4]),
            ([5, [[3, 1], [4, 0], [4, 2]]], [0, 0, 0, 1, 2]),
        ],
    ),
    (
        "technique_guard_cost",
        (
            "树用 parent 表示，根 0 的父亲为 -1，其他点的父节点编号更小。点 i 设岗要花 cost[i]，费用非负。一个岗能照看自己和所有相邻点，求覆盖全部点的最低总价。",
            "输入非空父节点数组 parent 和费用列表 cost。节点从 0 编号，parent[0]=-1，其他节点的父亲都在它前面。监控器装在 i，花费 cost[i]，能看到 i、它的父亲和孩子。怎样花最少的钱看住所有节点？只返回开销。",
            "从 0 编号的一棵树，parent[i] 是 i 的父节点且小于 i，根的父节点记成 -1。点价由 cost 给出。选一些点，使每个未选点至少有一个邻居被选中。返回最小总点价。",
        ),
        """def solve(parent, cost):
    n = len(parent)
    chosen = cost[:]
    free = [0] * n
    extra = [float('inf')] * n
    for i in range(n - 1, 0, -1):
        p = parent[i]
        covered = free[i] + extra[i]
        chosen[p] += min(chosen[i], free[i])
        best = min(chosen[i], covered)
        free[p] += best
        extra[p] = min(extra[p], chosen[i] - best)
    return min(chosen[0], free[0] + extra[0])""",
        [
            ([[-1], [3]], 3),
            ([[-1, 0], [8, 2]], 2),
            ([[-1, 0, 1], [3, 9, 1]], 4),
            ([[-1, 0, 0, 0], [4, 3, 3, 1]], 4),
            ([[-1, 0, 1, 2], [1, 5, 7, 2]], 3),
            ([[-1, 0, 0, 1, 1, 2], [7, 1, 2, 8, 8, 6]], 3),
            ([[-1, 0, 1, 2, 3], [4, 0, 2, 0, 4]], 0),
        ],
    ),
    (
        "technique_constrained_tree_budget",
        (
            "非空树用 parent 给出，0 为根，parent[0]=-1，其他节点的父亲编号小于自己。给定节点分数 score 和整数 k，0<=k<=点数。恰好选 k 个节点，选某点就得选它所有祖先，最大总分是多少？分数可负。",
            "输入 parent、score、k。科技树按从零开始的编号给出前置科技，根的前置为 -1，其余均指向更早的编号。解锁某项必须先解锁它的前置项。只解锁恰好 k 项能拿到的最高分是多少？每项只能选一次，k 合法。",
            "公司组织树 parent 根为 0 且 parent[0]=-1，上司编号都小于下属。每人能贡献 score 中对应的整数收益。选中的人都必须带上自己的直属上司，根除外。在总人数恰好为 k 的队伍中返回最大收益，允许选零人，k 不超过人数。",
        ),
        """def solve(parent, score, k):
    n = len(parent)
    dp = [[0, v] for v in score]
    for i in range(n - 1, 0, -1):
        p = parent[i]
        a, b = dp[p], dp[i]
        m = min(k, len(a) + len(b) - 2)
        c = [0] + [float('-inf')] * m
        for x in range(1, min(len(a), m + 1)):
            for y in range(min(len(b), m - x + 1)):
                c[x + y] = max(c[x + y], a[x] + b[y])
        dp[p] = c
    return dp[0][k]""",
        [
            ([[-1], [-9], 0], 0),
            ([[-1], [-9], 1], -9),
            ([[-1, 0, 1], [-2, -5, 30], 2], -7),
            ([[-1, 0, 0, 1], [4, -3, 8, 20], 3], 21),
            ([[-1, 0, 0, 1], [4, -3, 8, 20], 2], 12),
            ([[-1, 0, 0, 1, 2], [2, 3, 5, 7, 8], 4], 18),
            ([[-1, 0, 0, 0], [1, 2, 3, 4], 4], 10),
            ([[-1, 0], [1, 2], 0], 0),
        ],
    ),
    (
        "technique_unknown_alphabet",
        (
            "单词表 words 据说按未知字母顺序排好了，短前缀排在长词前。只考虑其中出现的小写字母。返回一种可能的字母排列，若有多种，取按普通字母表比较最小的那个字符串。无解返回空串。",
            "我有一串从小到大排好的词 words，里面只有小写英文字母，可有重复词。想反推这本字典的字母先后次序。前缀词必须在前，只列出现过的字母，选自然字典序最小的排列，不可能时给空字符串。",
            "为小写词列表 words 重建字母表，让原词序列按它非降排列。比较规则是先看首个不同字符，前缀较短者优先。返回全部出现过的字符各一次组成的最小可行字符串，答案之间按 a 到 z 比较。失败返回空串。",
        ),
        """def solve(words):
    import heapq
    graph = {x: set() for w in words for x in w}
    degree = dict.fromkeys(graph, 0)
    for a, b in zip(words, words[1:]):
        for x, y in zip(a, b):
            if x != y:
                if y not in graph[x]:
                    graph[x].add(y)
                    degree[y] += 1
                break
        else:
            if len(a) > len(b):
                return ''
    q = [x for x in graph if not degree[x]]
    heapq.heapify(q)
    ans = []
    while q:
        x = heapq.heappop(q)
        ans.append(x)
        for y in graph[x]:
            degree[y] -= 1
            if not degree[y]:
                heapq.heappush(q, y)
    return ''.join(ans) if len(ans) == len(graph) else ''""",
        [
            ([[]], ""),
            ([["abc"]], "abc"),
            ([["zz", "z"]], ""),
            ([["a", "b", "a"]], ""),
            ([["x", "xa", "xb", "xb"]], "abx"),
            ([["yz", "yx", "bz", "bx"]], "ybzx"),
            ([["za", "zb", "ca", "cb"]], "abzc"),
            ([["wrt", "wrf", "er", "ett", "rftt"]], "wertf"),
        ],
    ),
    (
        "technique_periodic_connections",
        (
            "共 n 个站 0..n-1，有向线路 trips 每项 [u,v,p,t]，从 u 到 v 每逢非负时刻为 p 的倍数就发车，路上耗时 t。p 为正整数，t 非负。时刻 0 从 0 出发，可等车或立即换乘，求到 n-1 最早时刻，无法到达返回 -1。",
            "输入 n 和线路表 trips。车站从零编号，一条 [u,v,p,t] 的车在时刻 0、p、2p 等从 u 开往 v，坐车花 t，p>0。你在零时到达首站，换乘不耗时。到末站最早几点？无路记 -1。",
            "n 个路由点编号从 0 起。单向链路 trips 中 [u,v,p,t] 只在时间为正周期 p 的倍数时允许出发，含零时，经过 t 时间到达。能在节点等候，也能到达即转发。从 0 在时刻 0 发给 n-1，最早送达时间是多少？不可达给 -1。",
        ),
        """def solve(n, trips):
    import heapq
    adj = [[] for _ in range(n)]
    for u, v, p, t in trips:
        adj[u].append((v, p, t))
    dist = [float('inf')] * n
    dist[0] = 0
    q = [(0, 0)]
    while q:
        time, u = heapq.heappop(q)
        if time != dist[u]:
            continue
        if u == n - 1:
            return time
        for v, p, t in adj[u]:
            end = time + (-time) % p + t
            if end < dist[v]:
                dist[v] = end
                heapq.heappush(q, (end, v))
    return -1""",
        [
            ([1, []], 0),
            ([2, [[1, 0, 1, 2]]], -1),
            ([2, [[0, 1, 5, 8], [0, 1, 12, 2]]], 2),
            ([3, [[0, 1, 4, 3], [1, 2, 7, 4]]], 11),
            ([3, [[0, 1, 5, 6], [1, 2, 3, 1]]], 7),
            ([3, [[0, 1, 4, 0], [1, 2, 7, 0]]], 0),
            ([4, [[0, 1, 2, 3], [1, 3, 12, 2], [0, 2, 1, 7], [2, 3, 4, 3]]], 11),
            ([4, [[0, 1, 2, 9], [0, 2, 5, 3], [2, 1, 2, 1], [1, 3, 5, 2]]], 7),
        ],
    ),
    (
        "technique_failure_links",
        (
            "给定文本 text 和非空短词列表 words，返回各词作为连续子串在文本中的出现次数，按原下标输出。允许重叠，重复词分别报告。用自动机一次扫描文本。",
            "我有一份正文 text 和词表 words，词都不为空。帮我一遍扫完正文，按词表原顺序列出每个词出现过几次。重叠命中都算，词表里有重复项也别删。",
            "日志是字符串 text，要同时搜 words 里的全部非空模式。区分大小写，每个匹配起点都计入，包括相交的匹配。用多模式匹配返回与 words 等长的频数表。",
        ),
        """def solve(text, words):
    go = [{}]
    ends = []
    for w in words:
        u = 0
        for x in w:
            u = go[u].setdefault(x, len(go))
            if u == len(go): go += [{}]
        ends += [u]
    fail = [0] * len(go)
    count = fail[:]
    def step(u, x):
        while u and x not in go[u]:
            u = fail[u]
        return go[u].get(x, 0)
    q = [0]
    for u in q:
        for x, v in go[u].items():
            if u: fail[v] = step(fail[u], x)
            q += [v]
    u = 0
    for x in text:
        u = step(u, x)
        count[u] += 1
    for u in reversed(q):
        count[fail[u]] += count[u]
    return [count[u] for u in ends]""",
        [
            (["", ["xy", "a"]], [0, 0]),
            (["aaaa", ["a", "aa", "aaa", "aaaa", "aaaaa"]], [4, 3, 2, 1, 0]),
            (["xxaba", ["b", "ab", "ba", "ab", "x"]], [1, 1, 1, 1, 2]),
            (["hehershe", ["he", "her", "hers", "she"]], [3, 1, 1, 1]),
            (["abc", []], []),
            (["aBaB", ["ab", "B", "aB"]], [0, 2, 2]),
            (["cababcab", ["abc", "ab", "cab", "b", "bc"]], [1, 3, 2, 3, 1]),
        ],
    ),
    (
        "technique_suffix_states",
        (
            "字符串 s 里有多少种非空连续子串？内容一样只计一次。请构建后缀自动机，字母表为小写英文。",
            "我想统计一段小写文本 s 中不同的非空片段，片段不能跳字，重复出现也只占一个名额。请用线性时间返回数量。",
            "输入由 a 到 z 组成的串 s。收集其所有非空切片，按字符串内容去重，集合大小是多少？不要真的逐个切片，希望总时间与串长成正比。",
        ),
        """def solve(s):
    go = [{}]
    link = [-1]
    size = [0]
    last = ans = 0
    for x in s:
        u = len(go)
        go += [{}]
        size += [size[last] + 1]
        link += [0]
        p = last
        last = u
        while p >= 0 and x not in go[p]:
            go[p][x] = u
            p = link[p]
        if p >= 0:
            q = go[p][x]
            k = size[p] + 1
            if size[q] != k:
                v = len(go)
                go += [dict(go[q])]
                size += [k]
                link += [link[q]]
                while p >= 0 and go[p].get(x) == q:
                    go[p][x] = v
                    p = link[p]
                link[q] = q = v
            link[u] = q
        ans += size[u] - size[link[u]]
    return ans""",
        [
            ([""], 0),
            (["a"], 1),
            (["aaaaa"], 5),
            (["abcde"], 15),
            (["ababa"], 9),
            (["abb"], 5),
            (["banana"], 15),
            (["abcbc"], 12),
        ],
    ),
    (
        "technique_mirror_tail",
        (
            "只能在字符串 s 末尾加字符。要得到回文，最短的完整结果是什么？要求线性时间，原串可以为空。",
            "一块牌子上已经写了 s，不能改动已有的字，也不能往前插入。请在右侧补尽可能少的字使整行正读反读相同，返回补好后的全串。请用线性算法。",
            "求以给定串 s 为前缀的最短回文串，按字符比较，保留大小写。用前缀函数或其他线性算法，直接返回整个回文。",
        ),
        """def solve(s):
    seq = list(reversed(s)) + [None] + list(s)
    pi = [0] * len(seq)
    for i in range(1, len(seq)):
        j = pi[i - 1]
        while j and seq[i] != seq[j]:
            j = pi[j - 1]
        if seq[i] == seq[j]:
            j += 1
        pi[i] = j
    return s + s[:len(s) - pi[-1]][::-1]""",
        [
            ([""], ""),
            (["x"], "x"),
            (["abca"], "abcacba"),
            (["abac"], "abacaba"),
            (["abcc"], "abccba"),
            (["rotor"], "rotor"),
            (["a#ba#"], "a#ba#ab#a"),
            (["Aaa"], "AaaA"),
        ],
    ),
    (
        "technique_two_spools",
        (
            "给定字符串 a、b、target。每一步只能从 a 或 b 的首部取走一个字符追加到结果。恰好用完两串并得到 target 的取法有几种？字符相同但来源不同也算不同，返回准确整数。",
            "两盘录音转成了 a、b 两串符号。只许交替或连续从任意一盘取下一个符号，不改变盘内顺序。要完整拼成 target，有几种选择录音来源的方案？两盘必须全部用完。",
            "统计把 a 和 b 的每个字符保持各自顺序填进 target 的方法数。每个位置只允许填一次，填好后必须与目标完全一致。区分来自 a 还是 b，不要取模。",
        ),
        """def solve(a, b, target):
    if len(a) + len(b) != len(target):
        return 0
    ways = [1] + [0] * len(b)
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i + j:
                x = target[i + j - 1]
                left = ways[j - 1] if j and b[j - 1] == x else 0
                up = ways[j] if i and a[i - 1] == x else 0
                ways[j] = left + up
    return ways[-1]""",
        [
            (["", "", ""], 1),
            (["abc", "", "abc"], 1),
            (["aa", "aa", "aaaa"], 6),
            (["a", "ab", "aab"], 2),
            (["ab", "ab", "abab"], 2),
            (["ab", "ab", "aabb"], 4),
            (["cat", "dog", "cdaotg"], 1),
            (["ab", "xy", "bxay"], 0),
            (["a", "", ""], 0),
        ],
    ),
    (
        "technique_overpainting",
        (
            "从空白纸带开始，每次选任意一段连续位置涂成同一个字符，允许覆盖原色。目标是字符串 s，最少要涂几次？",
            "刻字机每轮会用一个字盖满一段区间，长度和位置都能自选，刻过的地方能重刻。要印出 s，最少需要几轮？空串为 0。",
            "有 len(s) 个空格，每步把某段相邻的格子全部改成任意同一个字母。格子可以多次被改写。算出最终恰好拼出字符串 s 所需的最小操作数。",
        ),
        """def solve(s):
    n = len(s)
    dp = [[0] * (n + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n + 1):
            dp[i][j] = 1 + dp[i + 1][j]
            for k in range(i + 1, j):
                if s[k] == s[i]:
                    dp[i][j] = min(dp[i][j], dp[i + 1][k] + dp[k][j])
    return dp[0][n]""",
        [
            ([""], 0),
            (["zzzzzz"], 1),
            (["aba"], 2),
            (["aaabbb"], 2),
            (["abcdef"], 6),
            (["abacaba"], 4),
            (["ababab"], 4),
            (["cabbaac"], 3),
        ],
    ),
    (
        "technique_logic_trees",
        (
            "非空字符串 expr 中数字 0 或 1 与运算符 &、|、^ 交替出现。运算分别是与、或、异或。保持原顺序，统计完全二叉括号化后值为 1 的方案数，不取模。",
            "一个没有括号的逻辑式 expr 由真假位 1、0 以及与 &、或 |、异或 ^ 组成。没有默认优先级。把相邻部分两两合成，按二叉表达式树区分，有多少种结构能让结果为真？",
            "给合法式子 expr，首尾是 0 或 1，每两个相邻数字间有一个 &、| 或 ^，分别表示 AND、OR、XOR。允许任意补足括号来决定结合顺序，不能调换符号。返回值为 1 的不同表达式树个数。",
        ),
        """def solve(expr):
    from functools import lru_cache
    @lru_cache(None)
    def count(l, r):
        if l == r:
            x = int(expr[l])
            return 1 - x, x
        ans = [0, 0]
        for k in range(l + 1, r, 2):
            for x, a in enumerate(count(l, k - 1)):
                for y, b in enumerate(count(k + 1, r)):
                    z = {'&': x & y, '|': x | y, '^': x ^ y}[expr[k]]
                    ans[z] += a * b
        return ans
    return count(0, len(expr) - 1)[1]""",
        [
            (["1"], 1),
            (["0"], 0),
            (["1^1"], 0),
            (["0&1|1"], 1),
            (["1|0&0"], 1),
            (["1^1^1"], 2),
            (["1^0|0|1"], 3),
            (["1&1&1&1&1"], 14),
        ],
    ),
    (
        "technique_bracket_completion",
        (
            "字符串 s 只含左右圆括号和问号。把每个问号独立替换为一个左括号或右括号，有多少种方法让整个序列合法？空串视为合法，给出精确值。",
            "我有一条只写了 (、) 和 ? 的纸带 s。问号代表一个磨掉的括号，不能删掉。统计能恢复成多少个不同的正确嵌套的括号串。",
            "输入字符串 s，字符只能是 (、) 或 ?。每个 ? 必须选定为一个括号，最终每个前缀中左括号不少于右括号，且全串左右各半。求满足条件的填写总数。",
        ),
        """def solve(s):
    dp = {0: 1}
    for x in s:
        nxt = {}
        for n, ways in dp.items():
            if x != ')':
                nxt[n + 1] = nxt.get(n + 1, 0) + ways
            if x != '(' and n:
                nxt[n - 1] = nxt.get(n - 1, 0) + ways
        dp = nxt
    return dp.get(0, 0)""",
        [
            ([""], 1),
            (["?"], 0),
            (["(?"], 1),
            (["?()?"], 1),
            ([")??("], 0),
            (["(??)"], 2),
            (["??()??"], 2),
            (["????????"], 14),
        ],
    ),
    (
        "technique_shortest_supersequence",
        (
            "给 a、b 两个短字符串，返回同时包含两者为子序列的最短字符串。子序列不要求连续，同样短时选字典序最小的。",
            "两个人听写同一句话，分别记成了 a 和 b。他们只会漏字，不会写错或颠倒顺序。请还原一种可能的最短原文，多个候选中按字符字典序取最小值。输入较短。",
            "输入短串 a、b，构造一个字符串，可以只删除若干字符得到 a，也可以另选一组位置删除得到 b。优先最短，其次取字典序最小。返回构造结果。",
        ),
        """def solve(a, b):
    from functools import lru_cache
    @lru_cache(None)
    def best(i, j):
        if i == len(a):
            return b[j:]
        if j == len(b):
            return a[i:]
        if a[i] == b[j]:
            return a[i] + best(i + 1, j + 1)
        x = a[i] + best(i + 1, j)
        y = b[j] + best(i, j + 1)
        return min(x, y, key=lambda s: (len(s), s))
    return best(0, 0)""",
        [
            (["", ""], ""),
            (["abc", ""], "abc"),
            (["ab", "ba"], "aba"),
            (["zz", "a"], "azz"),
            (["banana", "ana"], "banana"),
            (["aba", "bab"], "abab"),
            (["ac", "bc"], "abc"),
            (["abc", "bcd"], "abcd"),
        ],
    ),
    (
        "technique_tiling_masks",
        (
            "给定非空等宽字符串列表 board，宽度不超过 9，点号是空格，井号是障碍。用横放或竖放的 1×2 骨牌恰好铺满空格，不能重叠或盖障碍。求铺法总数，全是障碍算一种。",
            "木板 board 每行一个字符串，列数为 1 到 9。每块砖恰好覆盖上下或左右相邻的两个点号。要用砖盖住所有点号且不碰井号，共有几种不同布局？同一布局铺砖顺序不同只算一次。",
            "棋盘 board 由 . 和 # 组成，各行长度一致且至多 9 列。把所有 . 分成互不相交的相邻格对，仅上下左右算相邻。返回分组方式数，空分组计 1。",
        ),
        """def solve(board):
    from collections import defaultdict
    w = len(board[0])
    dp = {0: 1}
    for row in board:
        for j, cell in enumerate(row):
            nxt = defaultdict(int)
            for mask, count in dp.items():
                m = mask >> 1
                if cell == '#':
                    if not mask & 1:
                        nxt[m] += count
                elif mask & 1:
                    nxt[m] += count
                else:
                    nxt[m | (1 << (w - 1))] += count
                    if j + 1 < w and not m & 1:
                        nxt[m | 1] += count
            dp = nxt
    return dp.get(0, 0)""",
        [
            ([["#"]], 1),
            ([["."]], 0),
            ([["..", ".."]], 2),
            ([["...", "..."]], 3),
            ([[".", ".", ".", "."]], 1),
            ([[".#", "#."]], 0),
            ([["...", ".#.", "..."]], 2),
            ([["....", "....", "...."]], 11),
        ],
    ),
    (
        "technique_island_shapes",
        (
            "矩形二进制矩阵 grid 里 1 为陆地，按四邻接划分岛屿。两座岛只要平移后可以重合，就算同一形状。不能旋转或反射，求不同的形状数。",
            "把 grid 中上下左右相邻的 1 看作同一块拼图，0 是空白。保留原方向，比较拼图的实际轮廓，能直接平移过去的归为一类。共有几类？grid 是非空 01 矩阵。",
            "给一个元素为 0 或 1 的非空二维数组 grid。找出所有值为 1 的四连通块，忽略所在位置，方向和内部空洞都保留。返回去重后的连通块种类数。",
        ),
        """def solve(grid):
    h, w = len(grid), len(grid[0])
    seen = set()
    shapes = set()
    for i in range(h):
        for j in range(w):
            if not grid[i][j] or (i, j) in seen:
                continue
            q = [(i, j)]
            seen.add((i, j))
            for x, y in q:
                for a, b in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if 0 <= a < h and 0 <= b < w and grid[a][b] and (a, b) not in seen:
                        q.append((a, b))
                        seen.add((a, b))
            shapes.add(frozenset((x-i, y-j) for x, y in q))
    return len(shapes)""",
        [
            ([[[0]]], 0),
            ([[[1]]], 1),
            ([[[1, 0], [0, 1]]], 1),
            ([[[1, 1, 0, 1], [0, 0, 0, 1]]], 2),
            ([[[1, 1, 0, 1, 1], [1, 0, 0, 1, 0]]], 1),
            ([[[1, 1, 0, 1, 1], [1, 0, 0, 0, 1]]], 2),
            ([[[1, 0, 1, 1, 0, 1, 1, 1]]], 3),
        ],
    ),
    (
        "technique_rook_run",
        (
            "矩形棋盘 board 是由点号和井号组成的字符串列表。车从左上角到右下角，每步沿一行或一列移动 1 到 k 格，途中不能经过或停在井号。两端为点号。求最少步数，不可达返回 -1。",
            "走廊地图 board 只含 . 和 #，# 为墙，起终点都是空地。你每次可以直走至多 k 格，不能穿墙，方向只能是上下左右之一。从左上角走到右下角最少要动几次？走不到就输出 -1。",
            "输入非空网格 board 和正整数 k。棋子每个回合能横着或竖着滑动不超过 k 个格子，不能拐弯也不能越过障碍 #。从左上角的 . 到右下角的 . 至少多少回合？不能到达返回 -1。",
        ),
        """def solve(board, k):
    h, w = len(board), len(board[0])
    dist = [[-1] * w for _ in board]
    dist[0][0] = 0
    q = [(0, 0)]
    for x, y in q:
        d = dist[x][y] + 1
        for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a, b = x, y
            for _ in range(k):
                a += i
                b += j
                if not (0 <= a < h and 0 <= b < w) or board[a][b] == '#':
                    break
                if dist[a][b] == -1:
                    dist[a][b] = d
                    q.append((a, b))
                elif dist[a][b] < d:
                    break
    return dist[-1][-1]""",
        [
            ([["."], 3], 0),
            ([[".#."], 4], -1),
            ([["......"], 2], 3),
            ([["...", "..."], 1], 3),
            ([["...", "..."], 3], 2),
            ([[".#.", ".#.", "..."], 2], 2),
            ([["...", "##.", "...", ".##", "..."], 3], 5),
            ([["..#.", ".#..", "##.."], 3], -1),
        ],
    ),
    (
        "technique_kings",
        (
            "在 n 行 m 列的空棋盘上恰好放 k 个相同的王，不能有两个王横向、纵向或对角相邻，求不同的摆法总数。n、m 为正数，m 不超过 7，k 非负。",
            "给 n、m、k，m<=7。要在 n×m 的每格最多种一株树，恰好种 k 株。两株树之间不能共边或共角。不同种法按占用格子集合区分，返回种法数。",
            "n 行、m 列的长方形方格纸上要涂黑 k 格。每一对黑格的行差和列差的绝对值至少有一个大于 1。列数至多 7，求满足条件的选择数，不取模。",
        ),
        """def solve(n, m, k):
    from collections import defaultdict
    rows = [s for s in range(1 << m) if not s & (s << 1)]
    dp = {(0, 0): 1}
    for _ in range(n):
        nxt = defaultdict(int)
        for (last, used), count in dp.items():
            blocked = last | (last >> 1) | (last << 1)
            for s in rows:
                total = used + s.bit_count()
                if total <= k and not s & blocked:
                    nxt[s, total] += count
        dp = nxt
    return sum(v for (s, u), v in dp.items() if u == k)""",
        [
            ([2, 3, 0], 1),
            ([3, 4, 1], 12),
            ([2, 2, 2], 0),
            ([1, 5, 2], 6),
            ([2, 3, 2], 4),
            ([3, 3, 2], 16),
            ([3, 3, 4], 1),
            ([3, 3, 5], 0),
        ],
    ),
    (
        "technique_color_change",
        (
            "需给一排房子上色，cost[i][j] 是房 i 涂颜色 j 的价格。每间恰选一种颜色。相邻同色连成一段，恰好要有 k 段。给非空费用矩阵 cost 和正数 k，返回最低总价，无法做到返回 -1。费用非负。",
            "要把布带做成恰好 k 个单色连续区，每个位置能任选颜色。矩阵 cost 的一行对应一格，一列对应一种颜色，元素是非负加工成本。连续同色算同一区。最低成本是多少？无解输出 -1。",
            "输入非空矩阵 cost 和 k>=1，按行顺序各挑一个元素，代价为挑出的非负整数之和。相邻两行选择不同列恰好发生 k-1 次。求最小代价，做不到给 -1。",
        ),
        """def solve(cost, k):
    inf = float('inf')
    dp = {(j, 1): x for j, x in enumerate(cost[0])}
    for row in cost[1:]:
        nxt = {}
        for (last, count), total in dp.items():
            for j, price in enumerate(row):
                groups = count + (last != j)
                if groups <= k:
                    key = j, groups
                    nxt[key] = min(nxt.get(key, inf), total + price)
        dp = nxt
    return min((v for (j, g), v in dp.items() if g == k), default=-1)""",
        [
            ([[[4, 2]], 1], 2),
            ([[[8], [0]], 2], -1),
            ([[[8], [0]], 1], 8),
            ([[[1, 2], [3, 1], [2, 5]], 1], 6),
            ([[[1, 2], [3, 1], [2, 5]], 2], 5),
            ([[[1, 2], [3, 1], [2, 5]], 3], 4),
            ([[[0, 0], [0, 0]], 3], -1),
            ([[[0, 3, 2], [5, 2, 6]], 2], 2),
        ],
    ),
    (
        "technique_optimal_search",
        (
            "键已严格递增，freq[i] 是查询第 i 个键的次数，均为非负整数。以这些键构造二叉搜索树，找到一个键花费从根到它经过的节点数，根花费 1。所有查询的最小总花费是多少？",
            "给按键值排好序的命中次数数组 freq。二叉搜索树的根算第 1 层，总代价等于各键所在层数乘以其命中次数再相加。树形可以自由选择，返回最小总代价。",
            "排好序的一排目标，目标 i 会被找 freq[i] 次。每次从整个范围开始，按固定策略选一个位置比较，未命中就继续在左半或右半查找。每比较一次付 1。所有目标都能找到，最少共付多少？",
        ),
        """def solve(freq):
    from itertools import accumulate
    n = len(freq)
    prefix = [0] + list(accumulate(freq))
    dp = [[0] * (n + 1) for _ in range(n + 1)]
    for width in range(1, n + 1):
        for i in range(n - width + 1):
            j = i + width
            best = min(dp[i][r] + dp[r + 1][j] for r in range(i, j))
            dp[i][j] = best + prefix[j] - prefix[i]
    return dp[0][n]""",
        [
            ([[]], 0),
            ([[6]], 6),
            ([[2, 8]], 12),
            ([[1, 1, 1]], 5),
            ([[8, 1, 1]], 13),
            ([[1, 1, 1, 1]], 8),
            ([[4, 2, 6, 3]], 26),
            ([[0, 3, 0, 0]], 3),
        ],
    ),
    (
        "technique_two_ends",
        (
            "整数数组 a 排成一行，两人轮流拿走最左或最右一个数并把它加到个人分数中，直到取空。可以有负数，双方都使自己的最终得分尽可能高。先手总分减后手总分是多少？",
            "桌上有按顺序摆放的牌 a，牌面是有符号整数。你和对手轮流从任一端取一张，不能跳过回合，直到没牌。你先取，双方都按最优策略，返回你的总点数比对方多多少，允许为负。",
            "列表 a 中每个整数代表一份收益。甲先乙后交替挑首项或末项，取走后获得该值，必须全部取完。若两人都聪明，求甲的最终收益与乙的最终收益之差，按甲减乙计算。",
        ),
        """def solve(a):
    dp = a[:]
    for width in range(2, len(a) + 1):
        for i in range(len(a) - width + 1):
            j = i + width - 1
            dp[i] = max(a[i] - dp[i + 1], a[j] - dp[i])
    return dp[0] if dp else 0""",
        [
            ([[]], 0),
            ([[-3]], -3),
            ([[7, -2]], 9),
            ([[1, 9, 1]], -7),
            ([[5, 3, 7, 10]], 5),
            ([[8, 15, 3, 7]], 11),
            ([[-1, -7, -2]], -6),
            ([[5, 5, 5, 5]], 0),
        ],
    ),
    (
        "technique_clique_cover",
        (
            "无向图有 n 个点 0..n-1，n<=14，边表 edges 每项 [u,v]。把所有点分组，每个点恰好进一组，组内任意两个不同点必须直接相连。问最少需要几组？",
            "有 n 位从 0 编号的嘉宾，至多 14 位。朋友关系 edges 为无向点对，同一桌的每两人必须互为朋友。桌子容量不限，所有人都要入座，最少开几桌？",
            "给 n 和由无向边 [u,v] 组成的 edges，编号从 0 起，n 不超过 14。将顶点集合拆成若干不交的完全子图，单点可以单独成组。求所需完全子图的最少数目。",
        ),
        """def solve(n, edges):
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    size = 1 << n
    good = [True] * size
    dp = [0] * size
    for mask in range(1, size):
        bit = mask & -mask
        rest = mask ^ bit
        neighbors = adj[bit.bit_length() - 1]
        good[mask] = good[rest] and rest & neighbors == rest
        if good[mask]:
            dp[mask] = 1
            continue
        best = dp[rest] + 1
        sub = rest
        while sub:
            if good[sub | bit]:
                best = min(best, dp[rest ^ sub] + 1)
            sub = (sub - 1) & rest
        dp[mask] = best
    return dp[-1]""",
        [
            ([0, []], 0),
            ([4, []], 4),
            ([2, [[0, 1]]], 1),
            ([3, [[0, 1], [0, 2], [1, 2]]], 1),
            ([4, [[0, 1], [0, 2], [0, 3]]], 3),
            ([5, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]]], 3),
            ([5, [[0, 1], [0, 2], [1, 2], [3, 4]]], 2),
        ],
    ),
    (
        "technique_update_best_run",
        (
            "给非空整数数组 a 和多次赋值 changes，每项 [i,x] 将第 i 项改为 x，下标从零起。每改完一次求当前数组中非空连续子数组的最大和。按顺序返回这些和，每次更新用对数时间。",
            "一串每日盈亏记录为 a，正负皆可且至少一天。修正单 changes 中的 [i,x] 将第 i 天改写成 x，天数从 0 计。每项修正生效后立即记录收益最高的连续一段的和，至少选一天。用线段树返回记录列表。",
            "输入整数列表 a 和操作表 changes。依次执行 a[i]=x，操作写成 [i,x]，0<=i<len(a)。每一步都问此时连续非空区间的元素总和最大是多少。给出整个答案数组，不能每一步都重新扫一遍。",
        ),
        """def solve(a, changes):
    def merge(u, v):
        x, p, q, r = u
        y, b, c, d = v
        return x+y, max(p, x+b), max(c, y+q), max(r, d, q+b)
    n = 1
    while n < len(a):
        n *= 2
    tree = [(0,) + (float('-inf'),) * 3] * (2 * n)
    def assign(i, x):
        i += n
        tree[i] = (x,) * 4
        while i > 1:
            i //= 2
            tree[i] = merge(tree[2*i], tree[2*i+1])
        return tree[1][3]
    for i, x in enumerate(a):
        assign(i, x)
    return [assign(i, x) for i, x in changes]""",
        [
            ([[1], []], []),
            ([[-4], [[0, -7], [0, 0], [0, 5]]], [-7, 0, 5]),
            ([[-1, -4, -3], [[0, -8], [2, -5]]], [-3, -4]),
            ([[1, -2, 3], [[1, 2], [0, -9], [2, -6]]], [6, 5, 2]),
            ([[2, -4, 3, -1, 5], [[1, 0], [3, -20], [0, 0]]], [9, 5, 5]),
            ([[1, 1, 1, 1], [[1, -4], [1, 0], [2, -4]]], [2, 3, 1]),
            ([[0, 0, 0], [[2, 4], [0, 5], [1, -2]]], [4, 9, 7]),
        ],
    ),
    (
        "technique_strict_dominance",
        (
            "点列表 points 的每个元素是整数三元组 [x,y,z]。统计有多少个点被另一个点在三个坐标上都严格超过。相同坐标的不同记录各算一个，要求 O(n log n)。",
            "产品的三项评分记录在 points 的每行。某款若能找到一款产品三项评分都比它高，就被淘汰。求淘汰产品总数，不能把并列也当成胜出。用排序和树状数组等高效方法。",
            "给整数列表 points，每项 [x,y,z] 是三门课的分数。对每名学生，若至少有一人每一科的分数都严格高于他，就记他一次。总共记录多少名学生？请用 O(n log n) 时间。",
        ),
        """def solve(points):
    from itertools import groupby
    order = sorted({y for x, y, z in points}, reverse=True)
    rank = {x: i for i, x in enumerate(order, 1)}
    tree = [float('-inf')] * (len(order) + 1)
    ans = 0
    for _, block in groupby(sorted(points, reverse=True), key=lambda p: p[0]):
        rows = list(block)
        for x, y, z in rows:
            i = rank[y] - 1
            while i:
                if tree[i] > z:
                    ans += 1
                    break
                i -= i & -i
        for x, y, z in rows:
            i = rank[y]
            while i < len(tree):
                tree[i] = max(tree[i], z)
                i += i & -i
    return ans""",
        [
            ([[]], 0),
            ([[[1, 1, 1]]], 0),
            ([[[1, 1, 1], [1, 2, 2], [2, 1, 2], [2, 2, 1]]], 0),
            ([[[0, 0, 0], [0, 0, 0], [1, 1, 1]]], 2),
            ([[[1, 1, 2], [2, 3, 4], [3, 4, 5]]], 2),
            ([[[-5, -1, -8], [-1, 0, -2], [-1, 2, -1]]], 1),
            ([[[1, 3, 5], [2, 2, 6], [3, 4, 5], [4, 3, 7]]], 1),
        ],
    ),
    (
        "technique_hull_area",
        (
            "输入二维整数点 points，每项 [x,y]，可重复。求所有点的凸包面积的两倍，返回整数。点全共线或不足三个不同点时返回 0。",
            "草地上的木桩位置由 points 给出，坐标都是整数，形式为 [横坐标,纵坐标]。用拉紧的橡皮筋包住所有木桩，求围住的面积乘以 2 后的整数值。无法围成有面积区域时给 0。",
            "给平面点集 points，重复点不影响结果。找包含这些点的最小凸多边形，输出其面积的两倍。坐标都是整数对，无点或退化时结果为零。请用 O(n log n) 时间。",
        ),
        """def solve(points):
    pts = sorted(set(map(tuple, points)))
    def half(seq):
        h = []
        for x, y in seq:
            while len(h) >= 2:
                a, b = h[-2]
                c, d = h[-1]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                h.pop()
            h.append((x, y))
        return h[:-1]
    hull = half(pts) + half(reversed(pts))
    area = 0
    for i, (x, y) in enumerate(hull):
        a, b = hull[i - 1]
        area += a*y - b*x
    return abs(area)""",
        [
            ([[]], 0),
            ([[[1, 2], [1, 2]]], 0),
            ([[[0, 0], [2, 2], [1, 1]]], 0),
            ([[[0, 0], [1, 0], [0, 1]]], 1),
            ([[[2, 0], [0, 3], [0, 0], [1, 1]]], 6),
            ([[[-1, -1], [1, 1], [1, -1], [-1, 1], [0, 1], [1, 1]]], 8),
            ([[[0, 2], [2, 0], [0, -2], [-2, 0], [0, 0]]], 16),
        ],
    ),
    (
        "technique_silhouette",
        (
            "楼群 buildings 给出若干 [l,r,h]，楼房覆盖左闭右开区间 [l,r)，高度 h>0，l<r。求天际线的所有变化点 [横坐标,变化后高度]，按横坐标递增，同一横坐标只记一次，无楼处高度为 0。",
            "把若干块矩形板竖到同一水平地面上。buildings 里每条记录 [左端,右端,正高度] 表示一块板，左端小于右端。自左向右扫，返回最高轮廓刚刚改变的坐标和新高度，输出嵌套列表，最后一块板结束时要降到 0。",
            "给定 buildings 中每座建筑的左界 l、右界 r 和正高度 h。用所有满足 l<=x<r 的建筑中的最大高度定义位置 x 处的轮廓，没有建筑为 0。按从左到右列出高度相对左侧有变化的 [x,高度]，不要重复记录平坦段。",
        ),
        """def solve(buildings):
    import heapq
    from collections import defaultdict
    events = defaultdict(list)
    for l, r, h in buildings:
        events[l].append((-h, r))
        events[r].append((0, r))
    q = [(0, float('inf'))]
    ans = []
    prev = 0
    for x in sorted(events):
        for item in events[x]:
            if item[0]:
                heapq.heappush(q, item)
        while q[0][1] <= x:
            heapq.heappop(q)
        height = -q[0][0]
        if height != prev:
            ans.append([x, height])
            prev = height
    return ans""",
        [
            ([[]], []),
            ([[[1, 3, 2]]], [[1, 2], [3, 0]]),
            ([[[1, 3, 4], [3, 5, 4]]], [[1, 4], [5, 0]]),
            ([[[2, 7, 1], [3, 5, 8]]], [[2, 1], [3, 8], [5, 1], [7, 0]]),
            ([[[-2, 0, 3], [1, 2, 4]]], [[-2, 3], [0, 0], [1, 4], [2, 0]]),
            ([[[3, 5, 3], [1, 3, 1], [3, 4, 8]]], [[1, 1], [3, 8], [4, 3], [5, 0]]),
            ([[[1, 2, 3], [1, 4, 3], [1, 2, 1]]], [[1, 3], [4, 0]]),
        ],
    ),
    (
        "technique_course_deadlines",
        (
            "每个课程在 courses 中记为 [时长,最晚结束时刻]，均为正整数。时刻 0 开始，一次只能上一门课，不能中断，可任意调换课程顺序，也可以不选。至多能按时完成几门不同的课？",
            "输入 courses 的每行给出一项工作需要的时间 d 和截止时间 t。所有工作从 0 时刻起都能开始，只有一名工人，可自行决定处理顺序，完成时刻等于 t 也算按时。最大可完成工作数量是多少？",
            "我要从列表 courses 中尽量多选一些任务，每项 [d,t] 均为正数，表示占用连续 d 个时间单位，必须在时刻 t 或之前完工。任务不能并行，起始时刻为 0。只用返回能安排的最多项数。",
        ),
        """def solve(courses):
    import heapq
    total = 0
    q = []
    for duration, deadline in sorted(courses, key=lambda row: row[1]):
        total += duration
        heapq.heappush(q, -duration)
        if total > deadline:
            total += heapq.heappop(q)
    return len(q)""",
        [
            ([[]], 0),
            ([[[2, 1], [4, 3]]], 0),
            ([[[3, 3], [1, 3], [1, 3], [1, 3]]], 3),
            ([[[1, 1], [1, 2], [3, 5]]], 3),
            ([[[5, 5], [2, 6], [2, 6], [2, 7]]], 3),
            ([[[10, 10], [3, 3], [8, 9], [4, 7]]], 2),
            ([[[6, 10], [4, 11], [3, 11], [2, 12], [2, 12]]], 4),
        ],
    ),
    (
        "technique_circular_supply",
        (
            "环上各站的补给量是 gas，走到下一站的消耗是 cost。等长非负整数列表，最后一站的下一站是第 0 站。空箱起步，先加再走，容量不限。找出能顺时针一圈全程非负的所有起点，下标升序，要求线性时间。",
            "给 gas 和 cost 两个等长数组。站 i 能免费拿 gas[i] 份补给，再耗 cost[i] 份走向下一站，末站接回首站，初始储量为 0。一次绕完一圈而不透支的出发站有哪些？返回从 0 编号的升序列表，时间 O(n)。",
            "输入同长非负列表 gas、cost。站点从零编号排成环，每经一站就先充 gas[i] 再扣 cost[i]。任选一站从零电量开始，按索引递增方向访问每个站一次并回到原点。请在线性时间列出电量从未变负的全部起点，按编号从小到大。",
        ),
        """def solve(gas, cost):
    from collections import deque
    n = len(gas)
    a = [x - y for x, y in zip(gas, cost)]
    prefix = [0]
    for x in a + a:
        prefix.append(prefix[-1] + x)
    q = deque()
    ans = []
    for i in range(1, 2 * n):
        while q and q[0] <= i - n:
            q.popleft()
        while q and prefix[q[-1]] >= prefix[i]:
            q.pop()
        q.append(i)
        if i >= n and prefix[q[0]] >= prefix[i - n]:
            ans.append(i - n)
    return ans""",
        [
            ([[], []], []),
            ([[1], [2]], []),
            ([[3], [3]], [0]),
            ([[1, 1, 1], [1, 1, 1]], [0, 1, 2]),
            ([[4, 0, 2], [1, 2, 1]], [0, 2]),
            ([[1, 0, 2], [1, 1, 1]], [2]),
            ([[2, 0, 2, 0], [1, 1, 1, 1]], [0, 2]),
            ([[1, 2, 3], [3, 2, 2]], []),
        ],
    ),
    (
        "technique_visible_towers",
        (
            "把高度 1 到 n 的 n 座塔排成一行。从左端依次看，仅比前面所有塔都高的可见，从右端同理。给正整数 n、left、right，求左右可见塔数恰好分别为 left 和 right 的排列个数，不取模。",
            "n 个身高各不相同的人排队，站在一头能看到最近的一人，再往后只有严格高于其前方所有人的人才看得见。给 n、left、right，从前看有 left 人，从后看有 right 人，问队伍可能的次序有多少种？n 至少为 1。",
            "求 1..n 的排列中，同时具有 left 个前缀新最大值、right 个后缀新最大值的排列数，从每端扫到的第一项也算。参数依次为 n、left、right，均为正整数，返回精确答案。",
        ),
        """def solve(n, left, right):
    from collections import defaultdict
    dp = {(1, 1): 1}
    for size in range(2, n + 1):
        nxt = defaultdict(int)
        for (l, r), count in dp.items():
            if l < left:
                nxt[l + 1, r] += count
            if r < right:
                nxt[l, r + 1] += count
            nxt[l, r] += (size - 2) * count
        dp = nxt
    return dp.get((left, right), 0)""",
        [
            ([1, 1, 1], 1),
            ([2, 2, 1], 1),
            ([2, 1, 1], 0),
            ([3, 2, 2], 2),
            ([4, 2, 2], 6),
            ([5, 2, 3], 18),
            ([5, 5, 1], 1),
            ([6, 4, 4], 0),
        ],
    ),
    (
        "technique_group_lamps",
        (
            "灯串 a 用 0、1 表示灭和亮，每次只能互换相邻两格。希望至少有 k 盏亮灯连续排在一起，k 是正数。求最少交换次数，亮灯不足 k 盏返回 -1。要求线性时间。",
            "整数列表 a 只有 0 和 1。允许重复交换两个相邻元素，怎样用最少次数得到长度为 k 的全 1 片段？只返回操作数，k>=1，无法做到给 -1，时间 O(n)。",
            "队伍 a 中每个人的队服为 0 或 1。每次让相邻两个人互换位置，目标是存在连续 k 人全部穿 1 号队服。给正整数 k，求最少需要交换几次。根本不够 k 人时返回 -1。请线性求解。",
        ),
        """def solve(a, k):
    pos = []
    for i, x in enumerate(a):
        if x:
            pos.append(i - len(pos))
    if len(pos) < k:
        return -1
    prefix = [0]
    for x in pos:
        prefix.append(prefix[-1] + x)
    ans = float('inf')
    for i in range(len(pos) - k + 1):
        j = i + k
        m = (i + j) // 2
        left = pos[m] * (m - i) - prefix[m] + prefix[i]
        right = prefix[j] - prefix[m] - pos[m] * (j - m)
        ans = min(ans, left + right)
    return ans""",
        [
            ([[], 1], -1),
            ([[0, 1], 1], 0),
            ([[1, 0, 0, 1], 2], 2),
            ([[0, 1, 1, 1], 3], 0),
            ([[1, 0, 1, 0, 1], 3], 2),
            ([[1, 0, 0, 0, 1, 0, 1], 2], 1),
            ([[1, 0, 1, 0, 1, 0, 1], 4], 4),
            ([[1, 0, 0, 1, 0, 0, 1], 4], -1),
        ],
    ),
)


_CASES = {source: cases for _, _, source, cases in _TASKS}


def samples():
    """Yield each paraphrase with a shared program and a stable family name."""
    for family, questions, source, _ in _TASKS:
        for question in questions:
            yield question, source, family


def examples(source, seed=412):
    """Fresh copies of deterministic hand-worked cases, in declaration order."""
    return deepcopy(_CASES[source.strip()])
