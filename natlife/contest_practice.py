"""Self-contained algorithm exercises. Solutions are inert strings for an isolated runner."""

from copy import deepcopy

# Each row holds a family, equivalent questions, one program, and hand-worked cases.
_TASKS = (
    (
        "contest_exact_variety",
        (
            "货架上商品类别依次为 nums，给定正数 k。挑连续的一段恰好有 k 种商品，一共有多少种挑法？按起止位置区分。",
            "整数列表 nums 和正整数 k，帮我数一数有且仅有 k 个不同值的非空连续子数组。",
            "播放记录 nums 里存的是歌手编号，想截一段连续记录，正好听到 k 位不同歌手（k 至少为 1）。有多少个起止区间符合？",
        ),
        """def solve(nums, k):
    def at_most(limit):
        freq = {}
        left = count = 0
        for right, x in enumerate(nums):
            freq[x] = freq.get(x, 0) + 1
            while len(freq) > limit:
                y = nums[left]
                freq[y] -= 1
                if freq[y] == 0:
                    del freq[y]
                left += 1
            count += right - left + 1
        return count
    return at_most(k) - at_most(k - 1)""",
        [
            ([[], 1], 0),
            ([[1, 2, 1, 2, 3], 2], 7),
            ([[4, 4, 4], 1], 6),
            ([[4, 4], 2], 0),
            ([[1, 2, 3], 3], 1),
            ([[-1, 0, 0, -1], 2], 5),
        ],
    ),
    (
        "contest_palindrome_cuts",
        (
            "我想把 s 切成几段，每段正着读倒着读都一样。最少切几刀？空串算 0 刀。",
            "求字符串 s 的最小回文分割切割次数。片段要连续并覆盖原串，不删字符，空字符串返回 0。",
            "手里这条字带 s 只能在相邻字符之间剪开，剪完每一段都要是回文。帮我算一下最少需要多少次剪切，没字就不用剪。",
        ),
        """def solve(s):
    n = len(s)
    if not n:
        return 0
    cuts = list(range(-1, n))
    for center in range(n):
        for start in (center, center - 1):
            left, right = start, center
            while left >= 0 and right < n and s[left] == s[right]:
                cuts[right + 1] = min(cuts[right + 1], cuts[left] + 1)
                left -= 1
                right += 1
    return cuts[n]""",
        [
            ([""], 0),
            (["a"], 0),
            (["aab"], 1),
            (["abaaba"], 0),
            (["xyz"], 2),
            (["abacdcx"], 2),
            (["banana"], 1),
        ],
    ),
    (
        "contest_subsequence_ways",
        (
            "长字符串 text 里能抽出多少个 word？只要求顺序不变，可以不连续，选的位置不同就分开计数。空目标算 1 种。",
            "给两个字符串 text 和 word，数数从前者删掉部分字符后得到后者的方案，允许一个都不删，按删除的下标集合区分。",
            "从字符流 text 里依次选位置拼出 word，有几种选法？不能重复用一个位置，必须从左到右选，目标为空时只有不选这一种。",
        ),
        """def solve(text, word):
    ways = [1] + [0] * len(word)
    for ch in text:
        for i in range(len(word), 0, -1):
            if word[i - 1] == ch:
                ways[i] += ways[i - 1]
    return ways[-1]""",
        [
            (["", ""], 1),
            (["", "a"], 0),
            (["abc", ""], 1),
            (["aaaa", "aa"], 6),
            (["babgbag", "bag"], 5),
            (["rabbbit", "rabbit"], 3),
            (["aba", "baa"], 0),
        ],
    ),
    (
        "contest_expression",
        (
            "请写个小计算器，输入字符串 expr，只含十进制整数、空格、加减乘、圆括号，允许正负号，表达式合法。按先乘后加减和括号优先算出整数结果，别用 eval。",
            "给你有效算式 expr，可能有空格、嵌套括号、一元正负号，二元运算只有 +、-、*。数字为十进制，按通常优先级返回值，不能调用 eval。",
            "帮我手写解析 expr，里面是十进制数和 + - * ( ) 以及空格，也可能出现 -(...) 这种写法。算式保证没错，求正常运算结果，不直接执行字符串。",
        ),
        """def solve(expr):
    s = expr.replace(" ", "")
    i = 0
    def atom():
        nonlocal i
        sign = 1
        while s[i] in "+-":
            if s[i] == "-":
                sign = -sign
            i += 1
        if s[i] == "(":
            i += 1
            value = expression()
            i += 1
        else:
            start = i
            while i < len(s) and s[i].isdigit():
                i += 1
            value = int(s[start:i])
        return sign * value
    def product():
        nonlocal i
        value = atom()
        while i < len(s) and s[i] == "*":
            i += 1
            value *= atom()
        return value
    def expression():
        nonlocal i
        value = product()
        while i < len(s) and s[i] in "+-":
            op = s[i]
            i += 1
            term = product()
            value += term if op == "+" else -term
        return value
    return expression()""",
        [
            (["0"], 0),
            (["3 + 12 * 2 - 5"], 22),
            (["-(2+3)*4"], -20),
            (["1-2-3"], -4),
            (["2 * -(-4 + 1)"], 6),
            (["3--2*(1+2)"], 9),
            (["((15))"], 15),
        ],
    ),
    (
        "contest_wildcard",
        (
            "有个小写字母串 text，想知道能否完整匹配模式 pattern。模式里的 ? 代替任一单字符，* 代替任意长度的串（可空），其他字母要相同。返回布尔值。",
            "把字符串 text 和通配符规则 pattern 拿来比较，问是否整串匹配。问号匹配恰好一位，星号匹配零位或更多，其余字符原样比对。",
            "我需要检查 text 是否符合 pattern，从头到尾都要对上。规则只有两个特殊符号，? 吃一个字符，* 吃任意个，允许不吃。能匹配就返回 True。",
        ),
        """def solve(text, pattern):
    i = j = 0
    star = -1
    matched = 0
    while i < len(text):
        if j < len(pattern) and pattern[j] == "*":
            star = j
            matched = i
            j += 1
        elif j < len(pattern) and pattern[j] in ("?", text[i]):
            i += 1
            j += 1
        elif star >= 0:
            matched += 1
            i = matched
            j = star + 1
        else:
            return False
    return all(ch == "*" for ch in pattern[j:])""",
        [
            (["", ""], True),
            (["", "***"], True),
            (["abc", ""], False),
            (["abc", "a*?c"], True),
            (["abbc", "a*c?"], False),
            (["adceb", "*a*b"], True),
            (["a", "??"], False),
        ],
    ),
    (
        "contest_shortest_subsequence_window",
        (
            "在 text 里截个最短的连续片段，让 word 能按顺序从片段中挑出来，不必挨着。返回片段本身，长度相同选最左边；找不到或 word 为空时给空串。",
            "输入字符串 text、word，找以 word 为子序列的最短子串。并列取开始位置最小的，返回该子串，无解返回空字符串，空目标也返回空串。",
            "记录 text 太长了，我只想保留一段连续原文，能够从左到右依次找到 word 的各个字符。把最短的那段发回来，平局取最早出现的，没找到或目标为空就返回空串。",
        ),
        """def solve(text, word):
    if not word:
        return ""
    starts = [-1] * len(word)
    best = ""
    for i, ch in enumerate(text):
        for j in range(len(word) - 1, -1, -1):
            if ch == word[j]:
                starts[j] = starts[j - 1] if j else i
        left = starts[-1]
        if left >= 0 and (not best or i - left + 1 < len(best)):
            best = text[left:i + 1]
    return best""",
        [
            (["abcdebdde", "bde"], "bcde"),
            (["ab", "ba"], ""),
            (["aaa", "aa"], "aa"),
            (["a", ""], ""),
            (["", "x"], ""),
            (["zxabybca", "ac"], "abybc"),
            (["axxbab", "ab"], "ab"),
        ],
    ),
    (
        "contest_repeat_decode",
        (
            "帮我展开字符串 s 里的重复写法，像 2[a3[b]] 就是 abbbabbb。小写字母原样保留，方括号前是非负十进制次数，可能多位，输入合法。返回展开结果。",
            "字符串 s 由小写字母和 k[片段] 组成，k 是非负整数，含义是连续复制片段 k 遍，括号允许嵌套。请把它还原成普通字符串，格式保证正确。",
            "压缩文本 s 里，数字后面一定跟一对方括号，表示其中内容要重复相应次数，其余是普通小写字母。次数可为零或多位数，结构可嵌套且合法，解码后是什么？",
        ),
        """def solve(s):
    stack = []
    parts = []
    number = 0
    for ch in s:
        if ch.isdigit():
            number = number * 10 + int(ch)
        elif ch == "[":
            stack.append((parts, number))
            parts = []
            number = 0
        elif ch == "]":
            segment = "".join(parts)
            parts, times = stack.pop()
            parts.append(segment * times)
        else:
            parts.append(ch)
    return "".join(parts)""",
        [
            ([""], ""),
            (["abc"], "abc"),
            (["3[a]2[bc]"], "aaabcbc"),
            (["2[a3[b]]"], "abbbabbb"),
            (["a0[xyz]b"], "ab"),
            (["10[x]"], "xxxxxxxxxx"),
            (["2[x2[y]z]q"], "xyyzxyyzq"),
        ],
    ),
    (
        "contest_minimum_words",
        (
            "把连续文本 text 切成词，词必须在字符串列表 words 里，词可以重复用。至少切出几个词才能刚好拼回原文？不行给 -1，空文本给 0。",
            "输入字符串 text 和非空单词组成的词典 words。求覆盖整个字符串所需的最少单词数，按顺序拼接，不允许重叠或留空，词可重复选，无解返回 -1。",
            "我想用现成的标签拼出 text，备选标签在 words 列表里，能反复拿同一种，不能把标签拆开。最少拿几个才能完全一样？拼不出就返回 -1。",
        ),
        """def solve(text, words):
    root = {}
    for word in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node[None] = True
    n = len(text)
    dp = [0] + [n + 1] * n
    for i in range(n):
        if dp[i] > n:
            continue
        node = root
        for j in range(i, n):
            if text[j] not in node:
                break
            node = node[text[j]]
            if None in node:
                dp[j + 1] = min(dp[j + 1], dp[i] + 1)
    return dp[n] if dp[n] <= n else -1""",
        [
            (["", []], 0),
            (["ab", []], -1),
            (["aaaaa", ["a", "aa"]], 3),
            (["abcd", ["abc", "ab", "cd"]], 2),
            (["abc", ["abc", "a", "bc"]], 1),
            (["cats", ["cat", "at"]], -1),
        ],
    ),
    (
        "contest_threshold_paths",
        (
            "有 n 个城市从 0 编号，双向道路 roads 按 [城市甲,城市乙,收费] 给出。对 queries 的每个 [起点,终点,上限]，只走单条收费严格小于上限的路能到吗？依次返回布尔列表，原地算能到。",
            "无向图有 n 个点（0 到 n-1），边列表 roads 每项 [u,v,w]。对 queries 中每个 [a,b,t] 判断两点间是否有路径满足每条边权都小于 t，允许零条边，按查询顺序给出 True 或 False 的列表。",
            "站点共 n 个，编号从 0 开始，roads 记录 [两端之一,另一端,长度]，可双向走。queries 里每项 [起点,目标,阈值]，长于或等于阈值的路禁行。返回逐项能否抵达的布尔列表，起终相同算能。",
        ),
        """def solve(n, roads, queries):
    parent = list(range(n))
    size = [1] * n
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edges = sorted(roads, key=lambda e: e[2])
    ans = [False] * len(queries)
    i = 0
    for j in sorted(range(len(queries)), key=lambda k: queries[k][2]):
        a, b, limit = queries[j]
        while i < len(edges) and edges[i][2] < limit:
            u, v, w = edges[i]
            i += 1
            x, y = root(u), root(v)
            if size[x] < size[y]:
                x, y = y, x
            if x != y:
                parent[y] = x
                size[x] += size[y]
        ans[j] = root(a) == root(b)
    return ans""",
        [
            ([1, [], []], []),
            ([1, [], [[0, 0, 0]]], [True]),
            ([2, [], [[0, 1, 9]]], [False]),
            ([2, [[0, 1, 4]], [[0, 1, 5], [1, 0, 4]]], [True, False]),
            ([3, [[1, 2, 5], [1, 0, 3]], [[2, 0, 6], [0, 2, 5], [0, 1, 4]]], [True, False, True]),
            ([3, [[0, 1, 7], [0, 1, 1]], [[0, 1, 3], [1, 2, 8]]], [True, False]),
        ],
    ),
    (
        "contest_flight_budget",
        (
            "共 n 个机场，编号从 0 开始。flights 每项是 [出发地,目的地,票价]，都是单程正价票。从 src 去 dst，最多转机 k 次，最少花多少？没航线给 -1，原地给 0。",
            "给 n 座城市（0 到 n-1）和有向航线 flights，每条按起点、终点、正费用排列。请算从 src 到 dst 经停不超过 k 站的最小总费用，最多坐 k+1 段，无法到达返回 -1，起终相同不用钱。",
            "机场数 n，航班表 flights 由 [起点,终点,价格] 构成，编号从 0 起，只能按方向飞，票价为正。想从 src 到 dst，最多换 k 次飞机，求最便宜的总价。同一机场返回 0，不可行返回 -1。",
        ),
        """def solve(n, flights, src, dst, k):
    costs = [None] * n
    costs[src] = 0
    for _ in range(k + 1):
        nxt = costs.copy()
        for a, b, price in flights:
            if costs[a] is None:
                continue
            value = costs[a] + price
            if nxt[b] is None or value < nxt[b]:
                nxt[b] = value
        costs = nxt
    return -1 if costs[dst] is None else costs[dst]""",
        [
            ([1, [], 0, 0, 0], 0),
            ([2, [[0, 1, 3]], 1, 0, 1], -1),
            ([3, [[0, 1, 2], [1, 2, 2]], 0, 2, 0], -1),
            ([3, [[0, 1, 2], [1, 2, 2], [0, 2, 9]], 0, 2, 1], 4),
            ([3, [[0, 1, 2], [1, 2, 2], [0, 2, 9]], 0, 2, 0], 9),
            ([4, [[0, 2, 7], [0, 1, 1], [1, 2, 1], [2, 3, 2]], 0, 3, 1], 9),
        ],
    ),
    (
        "contest_bridge_ids",
        (
            "有 n 个点（从 0 编号，最多 300），无向边 edges 按 [两端点] 给出，可能有重边或孤立点。单独删掉哪几条边会让连通块变多？返回这些边在输入里的下标，从 0 开始升序排。",
            "网点数 n 不超过 300，编号 0 至 n-1，双向连接 edges 的每项为 [u,v]，可能重复。请找出所有桥，用从 0 起的原始边序号表示，按从小到大返回列表。图未必连通。",
            "机器共 n 台（编号从 0 起，n≤300），线缆列表 edges 记录每根线连的两台机器，允许多根线连同一对。逐根假设只剪断这一根，哪些会让原来能互通的机器断开？按升序给出线缆的 0 起始编号。",
        ),
        """def solve(n, edges):
    graph = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges):
        graph[a].append((b, i))
        graph[b].append((a, i))
    order = [-1] * n
    low = [0] * n
    bridges = []
    clock = 0
    def visit(u, incoming):
        nonlocal clock
        order[u] = low[u] = clock
        clock += 1
        for v, edge in graph[u]:
            if edge == incoming:
                continue
            if order[v] < 0:
                visit(v, edge)
                low[u] = min(low[u], low[v])
                if low[v] > order[u]:
                    bridges.append(edge)
            else:
                low[u] = min(low[u], order[v])
    for i in range(n):
        if order[i] < 0:
            visit(i, -1)
    return sorted(bridges)""",
        [
            ([0, []], []),
            ([2, [[0, 1]]], [0]),
            ([2, [[0, 1], [1, 0]]], []),
            ([3, [[0, 1], [1, 2], [2, 0]]], []),
            ([4, [[2, 3], [1, 2], [0, 1], [2, 0]]], [0]),
            ([6, [[3, 4], [0, 1], [0, 1], [1, 2]]], [0, 3]),
            ([2, [[0, 0], [0, 1]]], [1]),
        ],
    ),
    (
        "contest_tree_cover",
        (
            "树上每个节点都能装监控，安装费在 cost 数组中，均非负。edges 里每项是相连的两个 0 起始节点编号。每条边至少一端装监控，最少花多少钱？空树返回 0。",
            "给节点权重列表 cost 和无向树的边列表 edges（每条是 [u,v]，编号从 0 起）。求一个点集让每条边都与选中的点相连，最小总权重是多少？权重非负，无点时为 0。",
            "水管网是一棵树。各站设岗的费用为 cost，连接关系 edges 是站点编号对，站点从 0 编号。每段管道至少有一头设岗，求最低总费用，费用非负，没管道可以不设岗。",
        ),
        """def solve(cost, edges):
    if not cost:
        return 0
    adj = [[] for _ in cost]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    parent = [-1] * len(cost)
    order = [0]
    for u in order:
        for v in adj[u]:
            if v != parent[u]:
                parent[v] = u
                order.append(v)
    take = cost.copy()
    skip = [0] * len(cost)
    for v in reversed(order[1:]):
        u = parent[v]
        take[u] += min(take[v], skip[v])
        skip[u] += take[v]
    return min(take[0], skip[0])""",
        [
            ([[], []], 0),
            ([[9], []], 0),
            ([[2, 7], [[0, 1]]], 2),
            ([[1, 9, 2], [[0, 1], [1, 2]]], 3),
            ([[4, 2, 3, 7], [[0, 2], [1, 0], [0, 3]]], 4),
            ([[4, 1, 2, 4], [[0, 1], [1, 2], [2, 3]]], 3),
        ],
    ),
    (
        "contest_pairing",
        (
            "每个人能接哪些任务都列在 choices 里，每行是一人的可选任务编号列表。每人最多接一个，每个任务也只能给一人，最多能安排多少人？人数不超过 200。",
            "给二分图左侧至多 200 个点的邻接表 choices，行中列出右侧可匹配的整数编号。求最大匹配的边数，同一个点不能用两次。",
            "同学们想选座位，choices 是各自愿意坐的座位号列表组成的列表，人不超过 200。座位不能重复分配，每人至多一个。能让几个人如愿？求最大人数。",
        ),
        """def solve(choices):
    owner = {}
    def assign(person, seen):
        for job in choices[person]:
            if job in seen:
                continue
            seen.add(job)
            if job not in owner or assign(owner[job], seen):
                owner[job] = person
                return True
        return False
    return sum(assign(i, set()) for i in range(len(choices)))""",
        [
            ([[]], 0),
            ([[[], []]], 0),
            ([[[4], [4], [4]]], 1),
            ([[[1, 2], [1]]], 2),
            ([[[0, 1], [1, 2], [0]]], 3),
            ([[[6, 6], [], [6, 7], [7]]], 2),
        ],
    ),
    (
        "contest_ticket_trail",
        (
            "我把单程票弄乱了，tickets 里的每张票都是 [出发站,到达站]，站名为字符串。从 start 出发，恰好用完所有票，重复票也要用。保证有解，请给出字典序最小的完整站名列表，含起点。",
            "有向边列表 tickets 的端点是字符串，边可以重复。求从 start 开始、每条边走一次的路径。保证能走完，若有多解，按经过的顶点序列比较字典序，返回最小的列表。",
            "已知行程碎片 tickets，每条按起点和终点站名排列，出发站是 start。把这些片段首尾接起，用光且不重复使用，能拼成的站名列表中字典序最小的是哪个？包含首站，保证可行。",
        ),
        """def solve(tickets, start):
    routes = {}
    for a, b in sorted(tickets, reverse=True):
        routes.setdefault(a, []).append(b)
    stack = [start]
    trail = []
    while stack:
        u = stack[-1]
        if routes.get(u):
            stack.append(routes[u].pop())
        else:
            trail.append(stack.pop())
    return trail[::-1]""",
        [
            ([[], "X"], ["X"]),
            ([[["A", "B"]], "A"], ["A", "B"]),
            ([[["A", "B"], ["A", "C"], ["C", "A"]], "A"], ["A", "C", "A", "B"]),
            ([[["S", "Z"], ["Z", "S"], ["S", "A"], ["A", "S"]], "S"], ["S", "A", "S", "Z", "S"]),
            ([[["A", "B"], ["B", "A"], ["A", "B"]], "A"], ["A", "B", "A", "B"]),
            ([[["Z", "Z"], ["Z", "Z"]], "Z"], ["Z", "Z", "Z"]),
        ],
    ),
    (
        "contest_two_seas",
        (
            "矩形高度表 heights 上，雨水可以向上下左右等高或更低的格子流。上边和左边是甲海，下边和右边是乙海，边格可直接入海。有多少个格子的水分别有路流进两片海？",
            "给二维整数地形 heights，只许从一个格子走到四邻里不高于自己的格子，能走到上边或左边，同时也能走到下边或右边的起点有几个？在边上也算到达。",
            "帮我统计 heights 这个矩形网格里有哪些水源能同时供给两组边界，只返回数量。第一组是顶行或最左列，第二组是底行或最右列。水只能水平竖直向低处或平处流，可走零步。",
        ),
        """def solve(heights):
    if not heights or not heights[0]:
        return 0
    m, n = len(heights), len(heights[0])
    def reach(row, col):
        seen = {(i, col) for i in range(m)}
        seen.update((row, j) for j in range(n))
        stack = list(seen)
        while stack:
            i, j = stack.pop()
            for x, y in ((i+1,j), (i-1,j), (i,j+1), (i,j-1)):
                if 0 <= x < m and 0 <= y < n and (x, y) not in seen:
                    if heights[x][y] >= heights[i][j]:
                        seen.add((x, y))
                        stack.append((x, y))
        return seen
    return len(reach(0, 0) & reach(m - 1, n - 1))""",
        [
            ([[]], 0),
            ([[[4]]], 1),
            ([[[1, 3, 2, 4]]], 4),
            ([[[1, 2], [2, 1]]], 2),
            ([[[2, 2], [2, 2]]], 4),
            ([[[1, 2, 3], [2, 3, 4], [3, 4, 5]]], 5),
            ([[[3, 3, 3], [3, 0, 3], [3, 3, 3]]], 8),
        ],
    ),
    (
        "contest_arrow_grid",
        (
            "地图 grid 是等长字符串的非空列表，每个字符 U D L R 表示上下左右的箭头。每次可改一个格子的箭头。最少改几次才能从左上角沿箭头走到右下角？每步一格，不能出界。",
            "给非空矩形字符串网格 grid，按 U 上、D 下、L 左、R 右移动到相邻格，越界禁止。可花 1 改写一个箭头，想从左上走到右下，求最小花费。",
            "机器人读 grid 里的路标，每行是字符串，UDLR 依次代表上、下、左、右，每步照箭头挪一格，不能走出矩形。要从左上出发到右下，至少重设多少个路标？网格非空。",
        ),
        """def solve(grid):
    m, n = len(grid), len(grid[0])
    current = [(0, 0)]
    seen = set()
    changes = 0
    while current:
        later = []
        while current:
            i, j = current.pop()
            if (i, j) in seen:
                continue
            if i == m - 1 and j == n - 1:
                return changes
            seen.add((i, j))
            for ch, x, y in (("U",i-1,j), ("D",i+1,j), ("L",i,j-1), ("R",i,j+1)):
                if 0 <= x < m and 0 <= y < n:
                    queue = current if grid[i][j] == ch else later
                    queue.append((x, y))
        current = later
        changes += 1""",
        [
            ([["U"]], 0),
            ([["RRU"]], 0),
            ([["LLL"]], 2),
            ([["RD", "UL"]], 0),
            ([["UU", "RR"]], 1),
            ([["LL", "UU"]], 2),
            ([["RRD", "DLL", "RRU"]], 0),
        ],
    ),
    (
        "contest_ones_rectangle",
        (
            "给一个只含整数 0 和 1 的矩阵 grid，找出全是 1 的最大矩形，边必须平行于网格。请在线性扫描所有格子的时间内返回面积，找不到就返回 0。",
            "地块 grid 中 1 可以种菜，0 不能。想挑一个行列连续、没有 0 的大长方形，最多占几格？请用 O(行数×列数) 的算法。",
            "像素表 grid 由 0、1 构成。要框选一整块由 1 组成的横平竖直的矩形，求最大面积，空表或全 0 返回 0。时间复杂度按格子数线性。",
        ),
        """def solve(grid):
    if not grid:
        return 0
    heights = [0] * (len(grid[0]) + 1)
    best = 0
    for row in grid:
        for j, cell in enumerate(row):
            heights[j] = heights[j] + 1 if cell else 0
        stack = [-1]
        for j, h in enumerate(heights):
            while stack[-1] != -1 and heights[stack[-1]] > h:
                height = heights[stack.pop()]
                best = max(best, height * (j - stack[-1] - 1))
            stack.append(j)
    return best""",
        [
            ([[]], 0),
            ([[[0, 0]]], 0),
            ([[[1], [1], [0]]], 2),
            ([[[1, 1, 1], [1, 1, 1]]], 6),
            ([[[1, 0, 1], [1, 1, 1], [1, 1, 0]]], 4),
            ([[[0, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 0]]], 6),
        ],
    ),
    (
        "contest_square_budget",
        (
            "矩阵 costs 记录每格非负价格，预算是非负整数 budget。买一块行列连续的正方形，格子价格加起来不能超预算，最大边长是多少？一格也买不起给 0。",
            "输入非负整数矩阵 costs、上限 budget（非负），求和不超过该上限的最大正方形子矩阵的边长。允许空矩阵，没合适的返回 0。",
            "每块地的清理费放在二维表 costs 里，手上有 budget 元。想清理一个边沿网格线的完整正方形，费用按格累加，最多能清出多长的边？钱数均非负，不可行返回 0。",
        ),
        """def solve(costs, budget):
    if not costs:
        return 0
    m, n = len(costs), len(costs[0])
    sums = [[0] * (n + 1) for _ in range(m + 1)]
    best = 0
    for i in range(1, m + 1):
        row = 0
        for j in range(1, n + 1):
            row += costs[i - 1][j - 1]
            sums[i][j] = sums[i - 1][j] + row
            r, c = i - best - 1, j - best - 1
            if r >= 0 and c >= 0:
                total = sums[i][j] - sums[r][j] - sums[i][c] + sums[r][c]
                if total <= budget:
                    best += 1
    return best""",
        [
            ([[], 3], 0),
            ([[[2]], 1], 0),
            ([[[0, 0], [0, 0]], 0], 2),
            ([[[1, 2], [3, 4]], 9], 1),
            ([[[1, 2], [3, 4]], 10], 2),
            ([[[9, 1, 1], [8, 1, 1]], 4], 2),
            ([[[2, 2, 2], [2, 1, 2], [2, 2, 2]], 17], 3),
        ],
    ),
    (
        "contest_alternating_paths",
        (
            "有 n 个点（n≥1，编号从 0 开始），red 和 blue 分别是红蓝有向边的列表，每条按 [起点,终点] 写。从 0 出发，相邻两条边颜色必须不同，第一条任选。求到各点最少边数列表，不可达写 -1。",
            "站点 0 至 n-1，红线 red、蓝线 blue 均由单向的站点对组成。每走一段就要换颜色，从 0 开始可以先走任意颜色。按站点编号返回最少段数，到不了为 -1，本站为 0，n 为正。",
            "给正整数 n，接着是有向边表 red 和 blue，分别代表两种颜色，每条记录从哪个点到哪个点。点从 0 编号，想从 0 走到各点，边的颜色严格交替，首色不限。请返回按编号排的最短步数列表，无路为 -1。",
        ),
        """def solve(n, red, blue):
    graph = [[[], []] for _ in range(n)]
    for color, edges in enumerate((red, blue)):
        for u, v in edges:
            graph[u][color].append(v)
    dist = [-1] * n
    queue = [(0, 0, 0), (0, 1, 0)]
    seen = {(0, 0), (0, 1)}
    for u, color, steps in queue:
        if dist[u] < 0:
            dist[u] = steps
        for v in graph[u][color]:
            state = (v, 1 - color)
            if state not in seen:
                seen.add(state)
                queue.append((v, 1 - color, steps + 1))
    return dist""",
        [
            ([1, [], []], [0]),
            ([3, [], []], [0, -1, -1]),
            ([3, [[0, 1], [1, 2]], []], [0, 1, -1]),
            ([3, [[1, 2]], [[0, 1]]], [0, 1, 2]),
            ([3, [[0, 1], [1, 2]], [[1, 1]]], [0, 1, 3]),
            ([4, [[0, 1], [1, 2]], [[0, 1], [2, 3]]], [0, 1, 2, 3]),
        ],
    ),
    (
        "contest_blocked_queens",
        (
            "棋盘 board 是 n 行字符串组成的正方形，点号能放棋，# 是禁放格但不挡攻击。放 n 个互不攻击的皇后，共几种摆法？不能同行同列或同斜线，旋转或翻转后位置不同也另算，空棋盘算 1。",
            "给定方形棋盘 board，用字符串列表表示，. 为空位，# 不可放。每行放一个皇后，不允许同列或在同一对角线上，禁格不会挡住视线。按位置计算有多少个方案？零行也有一种。",
            "想知道 board 上能摆出多少套皇后阵，棋盘是等边的字符串网格，每行每列都要恰好一个，任何斜线都不能有两个。只能放在 . 上，# 禁放且不阻挡。不同位置组合分别计，空盘返回 1。",
        ),
        """def solve(board):
    n = len(board)
    full = (1 << n) - 1
    allowed = []
    for row in board:
        mask = 0
        for j, ch in enumerate(row):
            if ch == ".":
                mask |= 1 << j
        allowed.append(mask)
    def place(i, cols, left, right):
        if i == n:
            return 1
        choices = allowed[i] & ~(cols | left | right) & full
        ways = 0
        while choices:
            bit = choices & -choices
            choices -= bit
            ways += place(i + 1, cols | bit, (left | bit) << 1, (right | bit) >> 1)
        return ways
    return place(0, 0, 0, 0)""",
        [
            ([[]], 1),
            ([["."]], 1),
            ([["#"]], 0),
            ([["..", ".."]], 0),
            ([["....", "....", "....", "...."]], 2),
            ([[".#..", "....", "....", "...."]], 1),
            ([[".....", ".....", ".....", ".....", "....."]], 10),
        ],
    ),
    (
        "contest_equal_buckets",
        (
            "能把正整数数组 nums 里的数分到 k 个非空组，让每组的和完全相同吗？k 为正，最多 15 个数，可打乱顺序，每个数只用一次而且都要用。返回布尔值。",
            "糖果包的重量是 nums，要分给 k 个小朋友，每人至少一包且总重量一样。最多 15 包，每包正整数克，不能拆包也不能有剩余，k 至少 1。这样分可行吗？",
            "输入至多 15 个正整数的列表 nums 和正整数 k。判断能否划分出 k 个和相等的非空子集，组内元素不必连续，原数组的每个位置都要分配一次。",
        ),
        """def solve(nums, k):
    if len(nums) < k or sum(nums) % k:
        return False
    target = sum(nums) // k
    values = sorted(nums, reverse=True)
    if values[0] > target:
        return False
    loads = [0] * k
    def put(i):
        if i == len(values):
            return True
        seen = set()
        for j in range(k):
            if loads[j] in seen or loads[j] + values[i] > target:
                continue
            seen.add(loads[j])
            loads[j] += values[i]
            if put(i + 1):
                return True
            loads[j] -= values[i]
        return False
    return put(0)""",
        [
            ([[], 1], False),
            ([[4], 1], True),
            ([[2, 2], 3], False),
            ([[1, 2, 3, 4], 3], False),
            ([[4, 3, 2, 3, 5, 2, 1], 4], True),
            ([[2, 2, 2, 2, 3, 4, 5], 4], False),
            ([[6, 1, 1], 2], False),
        ],
    ),
    (
        "contest_elevator",
        (
            "电梯要把一批人送完，weights 是每人体重，limit 是每趟载重上限。可任意分组，每趟不限人数，每人必须坐一次。最多 15 人，重量和上限为正整数，最少几趟？有人超重就给 -1。",
            "给正整数列表 weights 及正整数 limit，把物品任意装进同样的箱子，每箱总重不超过 limit，物品不能拆，至多 15 件。求最小箱数，无法装下返回 -1。",
            "有些货的重量记在 weights，一辆车每次最多拉 limit 这么重。货不超过 15 件，整件运输，顺序你定、每趟件数不限，均为正整数。全部运走至少几趟？空货 0 趟，办不到返回 -1。",
        ),
        """def solve(weights, limit):
    if not weights:
        return 0
    if max(weights) > limit:
        return -1
    n = len(weights)
    dp = [(n + 1, 0)] * (1 << n)
    dp[0] = (1, 0)
    for mask in range(1, 1 << n):
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            remaining -= bit
            trips, load = dp[mask - bit]
            w = weights[bit.bit_length() - 1]
            if load + w > limit:
                trips += 1
                load = 0
            dp[mask] = min(dp[mask], (trips, load + w))
    return dp[-1][0]""",
        [
            ([[], 4], 0),
            ([[5], 4], -1),
            ([[5, 5], 5], 2),
            ([[2, 3, 4], 10], 1),
            ([[4, 8, 6, 1], 10], 2),
            ([[6, 6, 6, 1], 10], 3),
            ([[2, 2, 2, 2, 3, 3], 7], 2),
        ],
    ),
    (
        "contest_clean_digits",
        (
            "给定非负整数 n（不超过 10 的 18 次方），从 0 数到 n 有多少个数的十进制表示里，相邻两位从不相同？两端都算，不写前导零。",
            "我想给 0 到 n 的编号去掉有连续相同数字的那些，比如 100 要去掉，101 可以保留。n 可达 10^18，按正常十进制写法，含 0 和 n，还剩多少个？",
            "输入上界 n，0≤n≤10^18。请统计闭区间 [0,n] 中十进制任意相邻数位都不同的整数个数，忽略前导零，0 也符合。",
        ),
        """def solve(n):
    digits = str(n)
    states = {(-1, True): 1}
    for ch in digits:
        nxt = {}
        for (last, tight), count in states.items():
            bound = int(ch) if tight else 9
            for d in range(bound + 1):
                if last == d:
                    continue
                value = -1 if last == -1 and d == 0 else d
                key = (value, tight and d == bound)
                nxt[key] = nxt.get(key, 0) + count
        states = nxt
    return sum(states.values())""",
        [
            ([0], 1),
            ([9], 10),
            ([11], 11),
            ([20], 20),
            ([99], 91),
            ([100], 91),
            ([101], 92),
            ([999], 820),
        ],
    ),
    (
        "contest_kth_multiset_word",
        (
            "把小写字符串 s 的所有字符重新排列，重复结果只算一次。按字典序从 1 开始排，第 k 个字符串是什么？k 为正数，超出范围就返回空串，不能枚举全部排列。",
            "输入小写字母串 s 和正整数 k，用完所有字母能组成的不同单词按升序排，想直接算出第 k 名，没这么多就给空字符串。相同字母不可区分。",
            "字条 s 里的字母可以任意换位置，请返回去重后按字典序数的第 k 种排法，序号从 1 起。字母全是小写，排不到就给空串，避免生成整个排列列表。",
        ),
        """def solve(s, k):
    freq = {}
    ways = 1
    for i, ch in enumerate(s, 1):
        freq[ch] = freq.get(ch, 0) + 1
        ways = ways * i // freq[ch]
    if k > ways:
        return ""
    result = []
    letters = sorted(freq)
    for size in range(len(s), 0, -1):
        for ch in letters:
            count = ways * freq[ch] // size
            if k > count:
                k -= count
            else:
                result.append(ch)
                freq[ch] -= 1
                ways = count
                break
    return "".join(result)""",
        [
            (["", 1], ""),
            (["baa", 1], "aab"),
            (["baa", 2], "aba"),
            (["baa", 3], "baa"),
            (["aab", 4], ""),
            (["aaaa", 2], ""),
            (["aabb", 5], "baba"),
            (["abc", 6], "cba"),
        ],
    ),
    (
        "contest_range_increments",
        (
            "初始整数数组 nums，依次处理 ops。每项 [l,r,d] 把下标 l 到 r 全部加 d，[i] 则读取当前下标 i 的值。下标从 0 起且两端都含，返回每次读取的结果列表，每步最多 O(log n)。",
            "有一排账户，余额为 nums，操作表 ops 中三元组 [左,右,增量] 对闭区间批量加钱，增量可负，单元素列表 [位置] 查询余额。按操作顺序返回查询值，位置从 0 数，单次操作要求对数时间。",
            "给定 nums 和混合指令 ops，想高效完成区间加和单点查。三项指令是 [起点,终点,加数]，两头都加；一项指令是 [查询位置]。所有下标合法且从 0 起，依次输出查询值的列表，每条指令 O(log n)。",
        ),
        """def solve(nums, ops):
    n = len(nums)
    tree = [0] * (n + 1)
    def add(index, value):
        i = index + 1
        while i <= n:
            tree[i] += value
            i += i & -i
    results = []
    for op in ops:
        if len(op) == 3:
            left, right, delta = op
            add(left, delta)
            add(right + 1, -delta)
        else:
            i = op[0] + 1
            value = nums[i - 1]
            while i:
                value += tree[i]
                i -= i & -i
            results.append(value)
    return results""",
        [
            ([[], []], []),
            ([[8], [[0], [0, 0, -10], [0]]], [8, -2]),
            ([[1, 2, 3], [[0, 2, 4], [0], [2]]], [5, 7]),
            ([[0, 0, 0], [[0, 1, 2], [1, 2, 3], [0], [1], [2]]], [2, 5, 3]),
            ([[1, 3], [[1, 1, 2]]], []),
            ([[-1, 0, 4, 2], [[2], [1, 2, -3], [3], [2], [1]]], [4, 2, 1, -3]),
        ],
    ),
    (
        "contest_envelopes",
        (
            "一堆信封 envelopes，每个给 [宽,高]。小信封的宽高都严格小于大信封才能塞进去，不许旋转。最多能套成几层？请用 O(n log n) 时间。",
            "envelopes 是一批矩形的宽高对，可以重新排列，不能转向。排成一条链时，下一张必须比上一张既宽又高。帮我求最长链的张数，复杂度 O(n log n)。",
            "给出袋子的尺寸列表 envelopes，每行依次是宽度、高度。想从小到大套成一摞，两项尺寸都要严格变大，不能交换宽和高。求这摞最多有几个袋子，空列表给 0，请做到 O(n log n)。",
        ),
        """def solve(envelopes):
    tails = []
    for w, h in sorted(envelopes, key=lambda p: (p[0], -p[1])):
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < h:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(tails):
            tails.append(h)
        else:
            tails[lo] = h
    return len(tails)""",
        [
            ([[]], 0),
            ([[[1, 2]]], 1),
            ([[[1, 1], [1, 2], [1, 3]]], 1),
            ([[[5, 4], [6, 4], [6, 7], [2, 3]]], 3),
            ([[[3, 1], [2, 2], [1, 3]]], 1),
            ([[[2, 3], [1, 3], [4, 5], [2, 3]]], 2),
        ],
    ),
    (
        "contest_queue_rebuild",
        (
            "排队信息 people 打乱了，每个人记成 [身高,前面身高大于等于自己的人数]。请按原来从队首到队尾的顺序返回这些二元列表，保证能还原。",
            "给定无序记录 people，每条 [h,k] 中 h 是身高，k 是排在该人前面且不比他矮的人数。帮忙重建队列，返回排好后的 [h,k] 列表，输入保证合法。",
            "我只记得每个人有多高，以及前面有多少人至少和他一样高。people 是这样的 [高度,人数] 记录的乱序列表，能排出合法的队伍。请返回从前往后排列的完整记录列表。",
        ),
        """def solve(people):
    queue = []
    for height, before in sorted(people, key=lambda p: (-p[0], p[1])):
        queue.insert(before, [height, before])
    return queue""",
        [
            ([[]], []),
            ([[[5, 0]]], [[5, 0]]),
            ([[[5, 2], [5, 0], [5, 1]]], [[5, 0], [5, 1], [5, 2]]),
            ([[[8, 0], [2, 0], [4, 0]]], [[2, 0], [4, 0], [8, 0]]),
            ([[[3, 1], [7, 0], [6, 1]]], [[7, 0], [3, 1], [6, 1]]),
            ([[[6, 0], [4, 2], [5, 0], [3, 3]]], [[5, 0], [6, 0], [4, 2], [3, 3]]),
        ],
    ),
    (
        "contest_rectangle_union",
        (
            "平面上有一批边平行于坐标轴的矩形 rects，每个是 [左,下,右,上] 四个整数坐标。重叠区域只算一次，求它们覆盖的总面积，允许零宽高。",
            "我想算几张长方形海报实际盖住的面积。rects 里每行是左下角 x、y 和右上角 x、y，边沿坐标轴，坐标为整数。请去掉重复覆盖部分，返回面积并集，空列表返回 0。",
            "给矩形列表 rects，各项 [x1,y1,x2,y2] 表示横坐标从 x1 到 x2、纵坐标从 y1 到 y2 的区域，坐标整数且端点有序。所有矩形合起来占地面积多少？相交部分别重复计。",
        ),
        """def solve(rects):
    xs = sorted({x for a, b, c, d in rects for x in (a, c)})
    area = 0
    for left, right in zip(xs, xs[1:]):
        spans = sorted((b, d) for a, b, c, d in rects if a <= left and c >= right)
        top = None
        height = 0
        for low, high in spans:
            if top is None or top < low:
                top = low
            if high > top:
                height += high - top
                top = high
        area += height * (right - left)
    return area""",
        [
            ([[]], 0),
            ([[[0, 0, 0, 5]]], 0),
            ([[[0, 0, 2, 2], [1, 1, 3, 3]]], 7),
            ([[[0, 0, 3, 3], [1, 1, 2, 2]]], 9),
            ([[[-3, -1, 0, 1], [0, -1, 2, 1]]], 10),
            ([[[1, 2, 3, 4], [1, 2, 3, 4], [1, 6, 3, 7]]], 6),
        ],
    ),
    (
        "contest_recurring_decimal",
        (
            "把整数分子 numerator 和非零整数分母 denominator 表示的分数转成十进制字符串。有限小数不补零，整数不带小数点，无限循环时用圆括号括起最短循环节，如 1/6 写成 0.1(6)。",
            "输入 numerator、denominator 两个整数，后者不为 0。请精确写出前者除以后者的十进制结果并作为字符串返回，负数带负号，有限部分不补尾零，循环从最早处以最短圆括号段表示。",
            "我想把 numerator 除以 denominator 打成字符串，两者均为整数且除数非零。能整除就只写整数，有限小数写到结束，若有循环用括号标出首次出现的最短一轮，例如 -1/3 得 -0.(3)。",
        ),
        """def solve(numerator, denominator):
    sign = "-" if numerator * denominator < 0 else ""
    bottom = abs(denominator)
    whole, remainder = divmod(abs(numerator), bottom)
    result = sign + str(whole)
    if not remainder:
        return result
    digits = []
    seen = {}
    while remainder and remainder not in seen:
        seen[remainder] = len(digits)
        digit, remainder = divmod(10 * remainder, bottom)
        digits.append(str(digit))
    if remainder:
        digits.insert(seen[remainder], "(")
        digits.append(")")
    return result + "." + "".join(digits)""",
        [
            ([0, -9], "0"),
            ([6, -3], "-2"),
            ([1, 8], "0.125"),
            ([1, 6], "0.1(6)"),
            ([-1, 3], "-0.(3)"),
            ([-22, -7], "3.(142857)"),
            ([1, 90], "0.0(1)"),
        ],
    ),
    (
        "contest_stock_pause",
        (
            "价格按天放在 prices 里，可做多次买卖，但最多持有一股，卖完第二天必须休息一天才可再买。开始和结束都空仓，每天最多一笔交易，无手续费，最大利润是多少？",
            "给非负股价列表 prices，允许反复低买高卖。每次一股、卖掉后隔一整天才能再买，不能同时持有多股或卖空，日内最多操作一次。请返回最终已实现的最大收益，可以不交易。",
            "一件商品每天的买卖价是 prices，起初手里没货，最多囤一件。每天能买或卖一次，也能不动；卖出的次日禁止买入。若最后也不留货，最多能赚多少钱？",
        ),
        """def solve(prices):
    if not prices:
        return 0
    holding = -prices[0]
    sold = rest = 0
    for p in prices[1:]:
        holding, sold, rest = max(holding, rest - p), holding + p, max(rest, sold)
    return max(rest, sold)""",
        [
            ([[]], 0),
            ([[7]], 0),
            ([[5, 4, 3]], 0),
            ([[1, 2, 3, 0, 2]], 3),
            ([[1, 5, 1, 5]], 4),
            ([[1, 5, 0, 1, 5]], 8),
            ([[0, 0, 2]], 2),
        ],
    ),
    (
        "contest_interval_cover",
        (
            "一条路从 0 延伸到 length，非负。路灯可照亮的闭区间列表是 spans，每项 [左端,右端]。至少开几盏才能把整段路连续照亮？接头处允许重合，办不到给 -1，长度为零不用开灯。",
            "给目标长度 length 和闭区间数组 spans，每个区间由有序的左右端点表示。返回覆盖 [0,length] 中所有实数位置所需的最少区间数，无法完全覆盖返回 -1，length 为 0 时返回 0。",
            "我要把从 0 到 length 的一段录像拼完整，备选片段 spans 按 [开始,结束] 记录，允许裁剪、重叠或首尾相接。最少得用几段？有缺口就返回 -1，时长为 0 返回 0。",
        ),
        """def solve(length, spans):
    intervals = sorted(spans)
    used = i = reach = 0
    while reach < length:
        farthest = reach
        while i < len(intervals) and intervals[i][0] <= reach:
            farthest = max(farthest, intervals[i][1])
            i += 1
        if farthest == reach:
            return -1
        reach = farthest
        used += 1
    return used""",
        [
            ([0, []], 0),
            ([1, []], -1),
            ([5, [[0, 2], [3, 5]]], -1),
            ([4, [[2, 4], [0, 2]]], 2),
            ([8, [[-1, 10], [0, 3]]], 1),
            ([8, [[0, 2], [0, 4], [2, 6], [4, 5], [6, 8]]], 3),
            ([2, [[0, 0], [1, 2]]], -1),
        ],
    ),
)


_CASES = {source: cases for _, _, source, cases in _TASKS}


def samples():
    """Yield all equivalent instructions with a stable family per problem."""
    for family, questions, source, _ in _TASKS:
        for prompt in questions:
            yield prompt, source, family


def examples(source, seed=412):
    """Return fresh argument lists in a fixed order. Hand-written cases need no seed."""
    return deepcopy(_CASES[source.strip()])
