"""Compositional practice problems with independent, small-instance oracles.

The first three switches in every family are binary. The last switch chooses
the requested result. All combinations belong to training. The generated
source is plain text, never imported or run by this module.
"""

from functools import lru_cache
from itertools import combinations, pairwise, permutations, product
from random import Random


def _lesson(params, body, zh, scenario, compact, english):
    header = f"solve({params})"
    prompts = (
        f"用 Python 3 写 {header}。{zh}",
        f"{scenario}请提交函数 {header} 的代码。",
        f"{compact}实现 {header}，只给 Python 代码。",
        f"Implement {header} in Python. {english}",
    )
    return prompts, f"def {header}:\n{body}"


def _digit(strict, different, limited, mode):
    bound = "1≤x<n" if strict else "1≤x≤n"
    count = "至多" if limited else "恰好"
    adjacent = "相邻位不能相同。" if different else "允许相邻位相同。"
    goal = ("个数", "数值之和", "列表[个数,数值之和]")[mode]
    limit = "at most" if limited else "exactly"
    repeat = "Forbid equal adjacent digits." if different else "Adjacent repeats are allowed."
    result = ("their count", "their sum", "[count,sum]")[mode]
    check = "used <= k" if limited else "used == k"
    if strict:
        check += " and not tight"
    guard = "            if x >= 0 and x == last:\n                continue\n" if different else ""
    answer = ("a", "b", "[a, b]")[mode]
    return _lesson(
        "n, d, k",
        f"""    from functools import lru_cache
    digits = str(n)
    m = len(digits)

    @lru_cache(None)
    def visit(i, last, used, tight):
        if i == m:
            return int(last >= 0 and {check}), 0
        top = int(digits[i]) if tight else 9
        a = b = 0
        for z in range(top + 1):
            x = -1 if last == -1 and z == 0 else z
{guard}            c, s = visit(i + 1, x, used + (x == d), tight and z == top)
            a += c
            b += s + c * z * 10 ** (m - 1 - i)
        return a, b

    a, b = visit(0, -1, 0, True)
    return {answer}
""",
        f"正整数n≤10^18，数字d和非负整数k。对{bound}，其无前导零十进制中d{count}出现k次。{adjacent}返回符合条件的整数的{goal}。",
        f"筛选编号x（{bound}，上界n至多10的18次方）。十进制编号不补零，指定数字d应有{count}k个，k≥0。{adjacent}要得到入选编号的{goal}。",
        f"数位统计。{bound}，n是至多19位的正整数。普通十进制表示中数字d有{count}k次，k非负。{adjacent}求所有这些x的{goal}，不可逐个枚举。",
        f"For positive n up to 10^18, select integers x with {bound} and {limit} k occurrences of digit d in decimal without leading zeros, k>=0. {repeat} Return {result}.",
    )


def _digit_cases(_spec, rng):
    yield [1, 1, 1]
    yield [10, 0, 1]
    yield [101, 0, 0]
    yield [1001, 0, 2]
    yield [411, 1, 2]
    yield [77, 7, 5]
    for _ in range(6):
        yield [rng.randint(1, 5000), rng.randrange(10), rng.randrange(4)]


def _digit_gold(spec, n, d, k):
    strict, different, limited, mode = spec
    matches = []
    for i in range(1, n + int(not strict)):
        s = str(i)
        if different and any(a == b for a, b in pairwise(s)):
            continue
        c = s.count(str(d))
        if c == k or (limited and c < k):
            matches.append(i)
    return (len(matches), sum(matches), [len(matches), sum(matches)])[mode]


def _trie(suffix, strict, fold, mode):
    side = "后缀" if suffix else "前缀"
    en_side = "suffix" if suffix else "prefix"
    relation = "真" if strict else ""
    en_relation = "proper " if strict else ""
    case = "忽略大小写" if fold else "区分大小写"
    en_case = "Ignore case" if fold else "Match case exactly"
    goal = ("个数", "总长度", "在词表中从1开始的序号之和")[mode]
    result = ("count", "total length", "sum of one-based dictionary positions")[mode]
    score = ("1", "len(word)", "i")[mode]
    transform = (".lower()" if fold else "") + ("[::-1]" if suffix else "")
    same = "" if strict else "        else:\n            total += node.get(None, 0)\n"
    return _lesson(
        "words, texts",
        f"""    root = {{}}
    for i, word in enumerate(words, 1):
        node = root
        for c in word{transform}:
            node = node.setdefault(c, {{}})
        node[None] = node.get(None, 0) + {score}
    ans = []
    for text in texts:
        node = root
        total = 0
        for c in text{transform}:
            total += node.get(None, 0)
            if c not in node:
                break
            node = node[c]
{same}        ans.append(total)
    return ans
""",
        f"词表words和查询texts均为ASCII字符串列表，可有空串。对每次查询找出作为它的{relation}{side}的词，{case}。词表重复项分开算。按查询顺序返回匹配词的{goal}列表，总时间随输入长度线性增长。",
        f"对texts中每条记录，从words里挑出是该记录{relation}{side}的所有词，{case}。可能有空串和重词，重词逐项统计。两表合计至多20万个ASCII字符。依次报告入选词的{goal}。",
        f"批量{side}检索，{case}。words、texts都是ASCII串列表，含空串也可。若词是查询串的{relation}{side}就命中。每个查询返回命中项的{goal}，重项按次计算，汇总为列表。要求线性时间。",
        f"For every text in texts, find dictionary entries from words that are a {en_relation}{en_side} of that text. {en_case}. Count duplicates separately. Return the {result} per query in order. ASCII strings may be empty. Use linear total time.",
    )


def _trie_cases(_spec, rng):
    yield [[], ["", "a"]]
    yield [["a"], []]
    yield [["", "", "a", "A", "a", "aba", "Ab", "ba"], ["", "a", "ab", "aba", "bbA", "Aa", "z"]]
    for _ in range(7):
        words = ["".join(rng.choices("abAB", k=rng.randrange(5))) for _ in range(10)]
        s = rng.choice(words)
        yield [words + [s], [s, "a" + s, s + "B", "b" + s + "A", s.swapcase()]]


def _trie_gold(spec, words, texts):
    suffix, strict, fold, mode = spec
    ans = []
    for key in texts:
        val = 0
        for i, word in enumerate(words, 1):
            if strict and len(word) >= len(key):
                continue
            text, pattern = (key.lower(), word.lower()) if fold else (key, word)
            if text.endswith(pattern) if suffix else text.startswith(pattern):
                val += (1, len(word), i)[mode]
        ans.append(val)
    return ans


def _edit(swap, fold, cheap, mode):
    rate = "较小" if cheap else "较大"
    pricing = "min" if cheap else "max"
    unit = "允许消耗各自相邻两字母，逆序相符花1。" if swap else "不允许换位。"
    case = "忽略大小写" if fold else "区分大小写"
    en_swap = "An adjacent reversed pair may align for 1." if swap else "No transpositions."
    en_case = "case-insensitive" if fold else "case-sensitive"
    goal = ("最小费用", "到目标每个前缀的最小费用列表", "从源每个前缀的最小费用列表")[mode]
    result = ("minimum cost", "costs to every target prefix", "costs from every source prefix")[mode]
    norm = "    source, target = source.lower(), target.lower()\n" if fold else ""
    exchange = (
        "            if i > 1 and j > 1 and source[i-2:i] == target[j-2:j][::-1]:\n"
        "                v = min(v, dp[i-2][j-2] + 1)\n"
        if swap
        else ""
    )
    answer = ("dp[n][m]", "dp[n]", "[row[m] for row in dp]")[mode]
    return _lesson(
        "source, target, add, remove",
        f"""{norm}    n, m = len(source), len(target)
    dp = [[j * add for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i * remove
        for j in range(1, m + 1):
            w = 0 if source[i-1] == target[j-1] else {pricing}(add, remove)
            v = min(dp[i-1][j-1] + w, dp[i-1][j] + remove, dp[i][j-1] + add)
{exchange}            dp[i][j] = v
    return {answer}
""",
        f"源串source、目标串target由英文字母组成。自左向右对齐，字母仅用一次。相同免费，插入花add，删除花remove，均为正整数，替换花二者{rate}值。{unit}{case}。求{goal}。前缀按长度从0到全长。串长≤500。",
        f"比较长度不超过500的两段英文source、target，{case}。逐段消耗两串，可删源字符花remove或补目标字符花add，均为正数。配对相同花0，不同花{pricing}(add,remove)。{unit}求{goal}，涉及前缀时按从空到完整排列。",
        f"英文字母序列对齐，{case}。源source到目标target，按序每个字符恰用一次。插入费add，删除费remove，均为正整数。相等免费，不同花两费的{rate}值。{unit}返回{goal}，前缀由短至长并含空串，时间O(nm+n+m)。",
        f"Align English strings <=500 left to right once ({en_case}). Insert/delete: add/remove>0. Equal: 0. Mismatch: {pricing}(add,remove). {en_swap} Return {result}. Prefixes from empty to full.",
    )


def _edit_cases(_spec, rng):
    yield ["", "", 1, 1]
    yield ["ab", "", 1, 3]
    yield ["", "abc", 3, 1]
    yield ["Aa", "aa", 2, 4]
    yield ["ab", "BA", 2, 4]
    yield ["abcd", "badc", 6, 2]
    yield ["CA", "ABC", 1, 1]
    for _ in range(5):
        yield ["".join(rng.choices("abAB", k=4)) for _ in range(2)] + [
            rng.randint(1, 4),
            rng.randint(1, 4),
        ]


def _edit_gold(spec, source, target, add, remove):
    swap, fold, cheap, mode = spec
    if fold:
        source, target = source.upper(), target.upper()

    def cost(s, t):
        if not s or not t:
            return len(s) * remove + len(t) * add
        options = [cost(s[1:], t) + remove, cost(s, t[1:]) + add]
        charge = sorted((add, remove))[0 if cheap else 1]
        options.append(cost(s[1:], t[1:]) + (s[0] != t[0]) * charge)
        if swap and len(s) >= 2 and s[:2] == t[:2][::-1]:
            options.append(cost(s[2:], t[2:]) + 1)
        return min(options)

    if mode == 0:
        return cost(source, target)
    if mode == 1:
        return [cost(source, target[:j]) for j in range(len(target) + 1)]
    return [cost(source[:i], target) for i in range(len(source) + 1)]


def _lift(arrival, exact, root_zero, mode):
    site = "到达点" if arrival else "出发点"
    bound = "走不够k步返回-1" if exact else "不足k步就停在根"
    start = "0号" if root_zero else "末号"
    relation = "小于" if root_zero else "大于"
    root = "0" if root_zero else "n - 1"
    order = "range(1, n)" if root_zero else "range(n - 2, -1, -1)"
    fail = (
        "        if k > depth[u]:\n            ans.append(-1)\n            continue\n" if exact else ""
    )
    depth = (
        f"    depth = [0] * n\n    for u in {order}:\n        depth[u] = depth[parent[u]] + 1\n"
        if exact
        else ""
    )
    step = "parent[u]" if arrival else "u"
    merge = ("a[u] + a[p[u]]", "a[u] ^ a[p[u]]", "max(a[u], a[p[u]])")[mode]
    update = ("total + value[j][u]", "total ^ value[j][u]", "max(total, value[j][u])")[mode]
    goal = ("和", "按位异或", "最大值")[mode]
    en_goal = ("sum", "bitwise XOR", "maximum")[mode]
    en_order = "smaller" if root_zero else "larger"
    en_turn = "arrival" if arrival else "departure"
    en_bound = "Return -1 for too few steps" if exact else "Stop early at the root"
    return _lesson(
        "parent, cost, queries",
        f"""    n = len(parent)
    root = {root}
{depth}    up = [[root if u == root else parent[u] for u in range(n)]]
    value = [[0 if u == root else cost[{step}] for u in range(n)]]
    for j in range(1, n.bit_length()):
        p, a = up[-1], value[-1]
        up.append([p[p[u]] for u in range(n)])
        value.append([{merge} for u in range(n)])
    ans = []
    for u, k in queries:
{fail}        total = 0
        for j in range(n.bit_length()):
            if k >> j & 1:
                total = {update}
                u = up[j][u]
        ans.append(total)
    return ans
""",
        f"树点0至n-1，parent为父数组，{start}点是根，父号-1，其余父号{relation}子号。cost是非负整数点费。对queries中的(u,k)，从u向上走k步，0≤k≤n。每步记{site}费用，求其{goal}，无步记0，{bound}。按序返回列表，点和查询各≤10万。",
        f"沿parent往上交费，节点从0编号。{start}为根父记-1，其余父号{relation}自己。点价cost非负整数。每条查询(u,k)从u出发向根走k条边，k在0至n内。{bound}。每条边取{site}点价，依次给出这些值的{goal}列表，空为0。规模10万。",
        f"批量祖先查询。n点树用parent与非负整数cost表示，点号从0开始，{start}根的父为-1，其他父号{relation}本点。queries给(u,k)，k∈[0,n]。上行k步，按{site}点权求{goal}，空为0。{bound}。返回有序答案列表，每问O(log n)。",
        f"Tree 0..n-1, root {root} has parent -1. Other parents have {en_order} ids. Costs are nonnegative integers. For each (u,k) walk k parent edges from u, 0<=k<=n. {en_bound}. Return a list of the {en_goal} of {en_turn} node costs per walk, 0 if empty. O(log n) per query.",
    )


def _lift_cases(spec, rng):
    root_zero = spec[2]

    def sample(p, values):
        n = len(p)
        if not root_zero:
            p = [n - 1 - i if i != -1 else -1 for i in p[::-1]]
            values = values[::-1]
        return [p, values, [[i, k] for i in range(n) for k in range(n + 1)]]

    yield sample([-1], [7])
    yield sample([-1, 0, 1, 2, 3], [2, 8, 5, 1, 4])
    yield sample([-1, 0, 0, 0], [0, 3, 4, 9])
    for _ in range(4):
        n = rng.randint(3, 9)
        yield sample(
            [-1] + [rng.randrange(i) for i in range(1, n)], [rng.randrange(32) for _ in range(n)]
        )


def _lift_gold(spec, parent, cost, queries):
    arrival, exact, _, mode = spec
    ans = []
    for u, k in queries:
        path = [u]
        while parent[u] != -1 and len(path) <= k:
            u = parent[u]
            path.append(u)
        if exact and len(path) <= k:
            ans.append(-1)
            continue
        paid = [cost[j] for j in (path[1:] if arrival else path[:-1])]
        bits = 0
        for v in paid:
            bits ^= v
        ans.append((sum(paid), bits, max(paid, default=0))[mode])
    return ans


def _reroot(weighted, terminal, absolute, mode):
    row = "(u,v,w)，w是正整数长度" if weighted else "(u,v)，长度1"
    where = "原树度数≤1的点" if terminal else "全部点"
    value = "绝对值" if absolute else "原值"
    goal = ("按点号返回全部得分", "返回得分最小的最小点号", "升序返回所有最高分点号")[mode]
    en_row = "(u,v,w) with positive integer length w" if weighted else "unit edges (u,v)"
    en_where = "nodes of degree <=1" if terminal else "all nodes"
    en_value = "abs(a[v])" if absolute else "a[v]"
    en_goal = ("scores in id order", "the smallest minimizing id", "all maximizing ids in order")[mode]
    edge = "u, v, w" if weighted else "u, v"
    length = "w" if weighted else "1"
    size = "abs(x)" if absolute else "x"
    if terminal:
        size += " if len(g[u]) <= 1 else 0"
    answer = (
        "return score",
        "return score.index(min(score))",
        "best = max(score)\n    return [i for i, x in enumerate(score) if x == best]",
    )[mode]
    return _lesson(
        "a, edges",
        f"""    n = len(a)
    g = [[] for _ in a]
    for {edge} in edges:
        g[u].append((v, {length}))
        g[v].append((u, {length}))
    mass = [{size} for u, x in enumerate(a)]
    parent = [-1] * n
    length = [0] * n
    order = [0]
    for u in order:
        for v, w in g[u]:
            if v != parent[u]:
                parent[v] = u
                length[v] = w
                order.append(v)
    score = [0] * n
    for v in order[:0:-1]:
        mass[parent[v]] += mass[v]
        score[0] += length[v] * mass[v]
    for v in order[1:]:
        score[v] = score[parent[v]] + length[v] * (mass[0] - 2 * mass[v])
    {answer}
""",
        f"非空无向树至多10万点，编号0到len(a)-1，整数权a，edges给{row}。每个u的得分为它到{where}的距离加权之和，目标点v的系数取a[v]的{value}。{goal}。要求线性时间。",
        f"在树上评价每个选址u，编号从0开始。各点数据为整数数组a，路表edges含{row}，双向。把{where}视为客户v，往返只计一次距离乘a[v]的{value}，加总为u得分。{goal}。n在1至10万内。",
        f"树上距离加权和。点号0起，点权数组a可含负整数，树边edges为{row}。对每个源点将到{where}的树距乘各终点权的{value}并累加。{goal}，线性求解非空树。",
        f"Undirected tree 0..len(a)-1 with signed integer data a and {en_row}. Each u scores the sum of distance(u,v) times {en_value} over {en_where} v. Return {en_goal}. Linear time, 1<=n<=100000.",
    )


def _reroot_cases(spec, rng):
    weighted = spec[0]
    for values in ([5], [0, 0], [-2, 3, -1], [-2, 0, 2, -5, 1]):
        yield [values, [[i - 1, i] + ([i] if weighted else []) for i in range(1, len(values))]]
    for _ in range(4):
        n = rng.randint(4, 9)
        nodes = rng.sample(range(n), n)
        edges = [
            [nodes[i], nodes[rng.randrange(i)]] + ([rng.randint(1, 7)] if weighted else [])
            for i in range(1, n)
        ]
        yield [[rng.randint(-7, 7) for _ in nodes], edges]


def _reroot_gold(spec, a, edges):
    _, terminal, absolute, mode = spec
    n = len(a)
    degree = [0] * n
    dist = [[float("inf") if i != j else 0 for i in range(n)] for j in range(n)]
    for u, v, *cost in edges:
        degree[u] += 1
        degree[v] += 1
        dist[u][v] = dist[v][u] = cost[0] if cost else 1
    for k, row in enumerate(dist):
        for column in dist:
            for j in range(n):
                column[j] = min(column[j], column[k] + row[j])
    scores = [
        sum(
            (abs(val) if absolute else val) * row[j]
            for j, val in enumerate(a)
            if not terminal or degree[j] <= 1
        )
        for row in dist
    ]
    if mode == 1:
        return min(range(n), key=scores.__getitem__)
    return [i for i, x in enumerate(scores) if x == max(scores)] if mode == 2 else scores


def _zeta(super_mask, proper, distinct, mode):
    side = "包含q所有1位" if super_mask else "所有1位均在q中"
    equal = "且x≠q" if proper else "，允许相等"
    times = "a先去重" if distinct else "a每项分别算"
    goal = ("个数", "数值总和", "各数的二进制1位数之和")[mode]
    en_side = "superset" if super_mask else "subset"
    en_equal = "proper " if proper else ""
    en_times = "Deduplicate a" if distinct else "Count duplicates separately"
    en_goal = ("count", "sum of their values", "sum of their popcounts")[mode]
    score = ("1", "x", "x.bit_count()")[mode]
    op = "=" if distinct else "+="
    cond = "not m & step" if super_mask else "m & step"
    correction = " - base[q]" if proper else ""
    return _lesson(
        "b, a, queries",
        f"""    n = 1 << b
    base = [0] * n
    for x in a:
        base[x] {op} {score}
    dp = base[:]
    for i in range(b):
        step = 1 << i
        for m in range(n):
            if {cond}:
                dp[m] += dp[m ^ step]
    return [dp[q]{correction} for q in queries]
""",
        f"整数b在0到18间，a和queries都是b位无符号整数列表。{times}。对查询q，筛选a中{side}的x{equal}。按查询顺序返回命中项的{goal}列表。预处理后每问O(1)。",
        f"b≤18种开关，a给一批非负掩码，queries逐个给目标掩码q。{times}。只统计{side}的x{equal}。逐问输出其{goal}，汇总成列表。a与查询各至多10万项。",
        f"位集合查询。位宽b∈[0,18]，a和queries中的掩码为非负整数。{times}。匹配规则为x{side}{equal}。按queries的顺序给出匹配元素的{goal}，单次查询常数时间。",
        f"0<=b<=18. Both lists contain unsigned b-bit masks. {en_times}. For each q in queries, select x in a whose set of 1-bits is a {en_equal}{en_side} of q's. Return the {en_goal} per query as a list in order. O(1) per query after preprocessing.",
    )


def _zeta_cases(_spec, rng):
    yield [0, [0, 0, 0], [0]]
    yield [1, [], [0, 1]]
    yield [3, [0, 1, 1, 2, 4, 7, 7], list(range(8))]
    yield [3, [5], []]
    for _ in range(5):
        b = rng.randrange(2, 6)
        yield [b, [rng.randrange(1 << b) for _ in range(18)], list(range(1 << b))]


def _zeta_gold(spec, b, a, queries):
    super_mask, proper, distinct, mode = spec
    ans = []
    for q in queries:
        total = 0
        for x in set(a) if distinct else a:
            small, big = (q, x) if super_mask else (x, q)
            if (small | big) == big and (not proper or small != big):
                total += (1, x, sum((x >> i) & 1 for i in range(b)))[mode]
        ans.append(total)
    return ans


def _color(both, same, fixed, mode):
    direction = "无向" if both else "有向"
    start = "有初始颜色color" if fixed else "第一步免费"
    comparison = "相同" if same else "不同"
    goal = (
        "按点号返回最小费用列表，不通为-1",
        "返回最小费用不超过非负预算k的可达点数",
        "升序返回最小费用不超过非负预算k的可达点号列表",
    )[mode]
    en_dir = "undirected" if both else "directed"
    en_start = "Start with previous color color" if fixed else "First edge is free"
    en_rule = "matches" if same else "differs from"
    en_goal = (
        "the list of minimum costs by id, -1 if unreachable",
        "the number of reachable nodes within budget k>=0",
        "sorted reachable ids within budget k>=0",
    )[mode]
    params = "n, edges, s" + (", color" if fixed else "") + (", k" if mode else "")
    reverse = "        g[v].append((u, c))\n" if both else ""
    initial = "[color]" if fixed else "[0, 1]"
    compare = "==" if same else "!="
    answer = (
        "[x if x != inf else -1 for x in cost]",
        "sum(x <= k for x in cost)",
        "[u for u in range(n) if cost[u] <= k]",
    )[mode]
    return _lesson(
        params,
        f"""    from collections import deque
    g = [[] for _ in range(n)]
    for u, v, c in edges:
        g[u].append((v, c))
{reverse}    inf = float('inf')
    d = [[inf, inf] for _ in range(n)]
    q = deque()
    for z in {initial}:
        d[s][z] = 0
        q.append((s, z, 0))
    while q:
        u, z, x = q.popleft()
        if x != d[u][z]:
            continue
        for v, c in g[u]:
            w = int(z {compare} c)
            y = x + w
            if y < d[v][c]:
                d[v][c] = y
                if w:
                    q.append((v, c, y))
                else:
                    q.appendleft((v, c, y))
    cost = [min(row) for row in d]
    return {answer}
""",
        f"{direction}图n点从0编号。edges是(u,v,c)，c为0或1。从s出发，{start}，若本边颜色与上次颜色{comparison}付1，否则0。走后颜色变成本边颜色。{goal}。s自身费用0。点边各至多10万。",
        f"从s沿{direction}线路edges旅行，站号0到n-1。线路(u,v,c)的颜色c只有0和1。{start}。每次走完记住本条线颜色，若它和之前颜色{comparison}收费1，否则免费。{goal}，含原地停留的s。要求线性时间。",
        f"二色边最短路。n点{direction}图edges中每条边(u,v,c)带二元颜色。点号从0开始。源s处{start}。累计相邻颜色{comparison}的次数为费用，空路为0。{goal}。O(n+边数)。",
        f"A graph ({en_dir}) on 0..n-1 has edges (u,v,c), c in {{0,1}}. From s pay 1 if an edge color {en_rule} the previous color, else 0. {en_start}. Staying at s costs 0. Return {en_goal}. Linear time.",
    )


def _color_cases(spec, rng):
    def case(n, edges, s, color, k):
        return [n, edges, s] + ([color] if spec[2] else []) + ([k] if spec[3] else [])

    yield case(1, [], 0, 1, 0)
    yield case(4, [[0, 1, 1], [1, 2, 1], [2, 2, 0]], 2, 0, 20)
    yield case(5, [[0, 1, 1], [0, 1, 0], [1, 2, 1], [1, 3, 0], [3, 2, 0]], 0, 1, 0)
    yield case(4, [[0, 1, 1], [1, 2, 1], [2, 3, 1]], 0, 0, 1)
    for _ in range(7):
        n = rng.randint(3, 7)
        edges = [[rng.randrange(n), rng.randrange(n), rng.randrange(2)] for _ in range(2 * n)]
        yield case(n, edges, rng.randrange(n), rng.randrange(2), rng.randrange(3))


def _color_gold(spec, n, edges, s, *args):
    both, same, fixed, mode = spec
    frontier = {(s, args[0] if fixed else None): 0}
    arcs = edges + ([[v, u, c] for u, v, c in edges] if both else [])
    for _ in range(2 * n):
        old = frontier.copy()
        for (pos, previous), paid in old.items():
            for u, v, c in arcs:
                if u == pos:
                    value = paid + int(previous is not None and (previous == c) == same)
                    if value < frontier.get((v, c), float("inf")):
                        frontier[v, c] = value
    costs = [min((v for (i, _), v in frontier.items() if i == u), default=-1) for u in range(n)]
    if not mode:
        return costs
    hits = [i for i, x in enumerate(costs) if 0 <= x <= args[-1]]
    return len(hits) if mode == 1 else hits


def _capacity(absolute, bounded, setup, mode):
    mass = "绝对值" if absolute else "与0的较大值"
    width = "每段至多width项，width≥1。" if bounded else "段长不限。"
    overhead = "每段另加固定非负整数fee。" if setup else "无额外费用。"
    result = (
        "返回最小峰值",
        "返回[最小峰值,达到它的最少段数]",
        "返回最佳分段的右开端点列表，编号从0起，多解取字典序最大",
    )[mode]
    en_mass = "abs(x)" if absolute else "max(x,0)"
    en_width = "Block length <=width, width>=1." if bounded else ""
    en_charge = " plus fee>=0 per block" if setup else ""
    en_result = (
        "the optimum",
        "[optimum,least block count attaining it]",
        "the lexicographically largest optimal list of 0-based exclusive ends",
    )[mode]
    args = "a, k" + (", width" if bounded else "") + (", fee" if setup else "")
    limit = "    if len(a) > k * width:\n        return None\n" if bounded else ""
    fill = "i - start == width or " if bounded else ""
    val = "abs(x)" if absolute else "max(x, 0)"
    charge = " + fee" if setup else ""
    answer = ("lo", "[lo, len(cuts(lo))]", "cuts(lo)")[mode]
    return _lesson(
        args,
        f"""{limit}    cost = [{val} for x in a]

    def cuts(cap):
        ends = []
        start = total = 0
        for i, x in enumerate(cost):
            if {fill}total + x{charge} > cap:
                ends.append(i)
                start = i
                total = 0
            total += x
        if a:
            ends.append(len(a))
        return ends

    lo = max(cost){charge} if a else 0
    hi = sum(cost){charge} if a else 0
    while lo < hi:
        mid = (lo + hi) // 2
        if len(cuts(mid)) <= k:
            hi = mid
        else:
            lo = mid + 1
    return {answer}
""",
        f"将整数数组a分成至多k个非空连续段，k≥1。{width}段费是各元素的{mass}之和。{overhead}最小化峰值即最大段费。{result}。空输入0段峰值0，不可行返回None。n≤10万。",
        f"从左向右分批处理a中全部整数，每项贡献其{mass}。每批代价是本批贡献之和。{overhead}最多k批，k为正。{width}求最大批代价尽量小的连续切分。{result}。无解为None。无任务则0批峰值0。最多10万项。",
        f"有序装箱，整数a按原顺序切至多k段，k>0。{width}元素重量为其{mass}，段代价取重量和。{overhead}压低最重段代价。{result}。空序列峰值0且不分段，无解返回None，不能用平方时间。",
        f"Split integer list a into <=k contiguous blocks, k>0. {en_width} Minimize peak sum of {en_mass}{en_charge}. Return {en_result}. Empty: 0 blocks, peak 0. Infeasible: None. n<=100000.",
    )


def _capacity_cases(spec, rng):
    def case(a, k, width, fee):
        return [a, k] + ([width] if spec[1] else []) + ([fee] if spec[2] else [])

    yield case([], 1, 1, 2)
    yield case([0, 0, 0], 4, 2, 2)
    yield case([-2, 3, -5], 1, 2, 0)
    yield case([2, 1, 1, 2, 1], 3, 3, 5)
    yield case([10**14, -(10**14), 1], 2, 2, 1)
    for _ in range(6):
        yield case(
            [rng.randint(-8, 7) for _ in range(rng.randint(2, 8))],
            rng.randint(1, 5),
            rng.randint(1, 6),
            rng.randint(0, 4),
        )


def _capacity_gold(spec, a, k, *args):
    absolute, bounded, setup, mode = spec
    n = len(a)
    width, fee = (args[0] if bounded else n), (args[-1] if setup else 0)
    choices = []
    if not a:
        choices.append((0, []))
    for size in range(1, min(k, n) + 1):
        for mid in combinations(range(1, n), size - 1):
            ends = [*mid, n]
            parts = [a[i:j] for i, j in zip([0, *mid], ends)]
            if all(len(p) <= width for p in parts):
                costs = [sum(abs(x) if absolute else max(x, 0) for x in p) + fee for p in parts]
                choices.append((max(costs), ends))
    if not choices:
        return None
    best = min(v for v, _ in choices)
    valid = [ends for v, ends in choices if v == best]
    return (best, [best, min(map(len, valid))], max(valid))[mode]


def _interval(touch, timed, fee, mode):
    allowed = "可以首尾相接" if touch else "首尾相接也算冲突"
    gain = "w乘时长" if timed else "w"
    if fee:
        gain += "减固定整数fee"
    goal = ("最大收益", "最优方案数模1000000007", "[最大收益,最优方案数模1000000007]")[mode]
    en_rule = "end<=next start" if touch else "end<next start"
    en_gain = "w*(r-l)" if timed else "w"
    if fee:
        en_gain += "-fee"
    en_goal = (
        "maximum gain",
        "number of optima mod 1000000007",
        "[best gain,number of optima mod 1000000007]",
    )[mode]
    search = "bisect_right" if touch else "bisect_left"
    reward = ("w * (r - l)" if timed else "w") + (" - fee" if fee else "")
    result = ("best[-1]", "ways[-1]", "[best[-1], ways[-1]]")[mode]
    return _lesson(
        "jobs, fee" if fee else "jobs",
        f"""    from bisect import {search}
    ends = []
    best = [0]
    ways = [1]
    for l, r, w in sorted(jobs, key=lambda row: row[1]):
        j = {search}(ends, l)
        take = best[j] + {reward}
        skip = best[-1]
        score = max(skip, take)
        count = ways[j] if score == take else 0
        if score == skip:
            count += ways[-1]
        ends.append(r)
        best.append(score)
        ways.append(count % 1000000007)
    return {result}
""",
        f"jobs有至多10万项(l,r,w)，均为整数且l<r。选若干互不重叠的任务，{allowed}。每项收益为{gain}。允许空选，同内容不同位置视作不同任务。总收益尽量大，返回{goal}。",
        f"场地预订jobs中的(l,r,w)从l到r，l<r，权w可为负，净赚{gain}。选不相交的订单子集，{allowed}，编号区分重复订单。可以全部放弃。求{goal}，时间O(n log n)。",
        f"带权区间调度。jobs各行给整数起止l<r和整数w。每段收入{gain}。{allowed}，不能重叠。按下标集合区分方案，含空集。对至多10万区间求{goal}。",
        f"Select a subset of jobs (l,r,w) with l<r and signed integers. Require {en_rule}. Gain per job is {en_gain}. Distinct indices count separately. Empty subset allowed. Return {en_goal}. Up to 100000 jobs.",
    )


def _interval_cases(spec, rng):
    def case(jobs, cost):
        return [jobs, cost] if spec[2] else [jobs]

    yield case([], 2)
    yield case([[0, 1, -2]], 0)
    yield case([[0, 1, 2], [1, 2, 2], [0, 2, 3], [1, 2, 2]], 1)
    yield case([[0, 2, 0], [2, 3, 0], [0, 1, 0], [0, 1, 0]], 0)
    for _ in range(6):
        jobs = []
        for _ in range(rng.randint(2, 8)):
            l = rng.randint(-3, 5)
            jobs.append([l, l + rng.randint(1, 4), rng.randint(-2, 6)])
        yield case(jobs, rng.randint(-1, 3))


def _interval_gold(spec, jobs, fee=0):
    touch, timed, _, mode = spec
    profits = []
    for size in range(len(jobs) + 1):
        for plan in combinations(jobs, size):
            if any(min(a[1], b[1]) - max(a[0], b[0]) >= int(touch) for a, b in combinations(plan, 2)):
                continue
            profits.append(sum(w * (r - l if timed else 1) - fee for l, r, w in plan))
    best = max(profits)
    count = profits.count(best) % 1000000007
    return (best, count, [best, count])[mode]


def _permute(cycle, far, unique, mode):
    scope = "末项与首项也相邻，包括长度1" if cycle else "首尾不额外相邻"
    test = "至少" if far else "至多"
    same = "相同数值序列只算一次" if unique else "相等元素按原下标区分，允许结果重复"
    goal = ("方案数", "所有数值序列按字典序排列的列表", "所有方案第一项之和，无方案返回0")[mode]
    en_scope = "Also compare last to first even for length 1" if cycle else "No wraparound"
    en_test = "at least" if far else "at most"
    en_same = (
        "Deduplicate identical value sequences"
        if unique
        else "Distinguish original indices, keeping duplicates"
    )
    en_goal = (
        "the count",
        "all value lists in lexicographic order",
        "the sum of first elements over solutions, 0 if none",
    )[mode]
    compare = "<" if far else ">"
    dedup = (
        "            if i and x == a[i-1] and not used[i-1]:\n                continue\n"
        if unique
        else ""
    )
    closing = (
        f"            if abs(path[-1] - path[0]) {compare} d:\n                return\n" if cycle else ""
    )
    init = "[]" if mode == 1 else "0"
    action = ("ans += 1", "ans.append(path[:])", "ans += path[0]")[mode]
    # Index-distinct branches for equal values can revisit an earlier value-prefix.
    answer = "sorted(ans)" if mode == 1 and not unique else "ans"
    return _lesson(
        "a, d",
        f"""    a = sorted(a)
    n = len(a)
    used = [False] * n
    path = []
    ans = {init}

    def visit():
        nonlocal ans
        if len(path) == n:
{closing}            {action}
            return
        for i, x in enumerate(a):
            if used[i]:
                continue
{dedup}            if path and abs(path[-1] - x) {compare} d:
                continue
            used[i] = True
            path.append(x)
            visit()
            path.pop()
            used[i] = False

    visit()
    return {answer}
""",
        f"重排整数数组a的全部元素，长度1至8，d≥0。相邻差的绝对值必须{test}d，{scope}。{same}。用回溯法返回{goal}。",
        f"把1至8张牌a全部排好。相邻两张的数字差取绝对值应{test}d，d非负，{scope}。{same}。请逐步剪枝，求{goal}。",
        f"受限全排列。非空整数列表a至多8项，要求相邻两数距离{test}非负数d。{scope}，{same}。按条件搜索得到{goal}。",
        f"Permute all elements of integer list a, length 1..8. Neighboring absolute differences must be {en_test} d>=0. {en_scope}. {en_same}. Use backtracking. Return {en_goal}.",
    )


def _permute_cases(_spec, rng):
    yield [[3], 1]
    yield [[5, 5, 5], 0]
    yield [[-3, 2, -3, 6], 4]
    yield [[0, 0, 1, 1, 2], 1]
    for _ in range(5):
        yield [[rng.randrange(-3, 5) for _ in range(rng.randint(2, 6))], rng.randrange(5)]


def _permute_gold(spec, a, d):
    cycle, far, unique, mode = spec
    results = []
    for p in permutations(a):
        gaps = [abs(x - y) for x, y in zip(p, p[1:] + (p[:1] if cycle else ()))]
        if all(v >= d if far else v <= d for v in gaps):
            results.append(p)
    if unique:
        results = list(set(results))
    if mode == 1:
        return [list(p) for p in sorted(results)]
    return len(results) if mode == 0 else sum(p[0] for p in results)


def _median(suffix, upper, absolute, mode):
    side = "后缀a[i:]" if suffix else "前缀a[:i+1]"
    middle = "较大" if upper else "较小"
    norm = "先把各数变成绝对值" if absolute else "保留各数原值"
    goal = ("中位数m", "将所有低于m的元素补到m所需的增量总和", "[中位数m,各数与m的绝对差之和]")[mode]
    en_side = "suffix a[i:]" if suffix else "prefix a[:i+1]"
    en_middle = "upper" if upper else "lower"
    en_norm = "Take absolute values first." if absolute else "Use signed values."
    en_goal = ("m", "sum of max(m-x,0) over its elements x", "[m,sum of absolute deviations from m]")[
        mode
    ]
    source = "reversed(a)" if suffix else "a"
    replace = "        x = abs(x)\n" if absolute else ""
    target = "i // 2 + 1" if upper else "(i + 1) // 2"
    result = ("m", "m * len(low) - left", "[m, m * len(low) - left + right - m * len(high)]")[mode]
    answer = "ans[::-1]" if suffix else "ans"
    return _lesson(
        "a",
        f"""    from heapq import heappush, heappop
    low = []
    high = []
    left = right = 0
    ans = []
    for i, x in enumerate({source}, 1):
{replace}        if not low or x <= -low[0]:
            heappush(low, -x)
            left += x
        else:
            heappush(high, x)
            right += x
        size = {target}
        if len(low) > size:
            y = -heappop(low)
            heappush(high, y)
            left -= y
            right += y
        elif len(low) < size:
            y = heappop(high)
            heappush(low, -y)
            right -= y
            left += y
        m = -low[0]
        ans.append({result})
    return {answer}
""",
        f"整数a长度n≤10万，{norm}。对每个i取{side}，其中位数m在偶数长度时取中间两数中{middle}的。求各段的{goal}。按i从0到n-1依次返回列表，要求O(n log n)。",
        f"采样a可能为空，{norm}。把各位置i对应的{side}作为一组。偶数项时以中间{middle}项作为中位数m。每组都算{goal}，结果按i升序输出。至多10万整数。",
        f"动态中位数。给整数数组a，{norm}，遍历全部非空{side}。偶数长度取{middle}中位数m。返回{goal}组成的列表，结果按i升序。总时间O(n log n)。",
        f"Given integer list a, consider each {en_side}. {en_norm} Let m be the {en_middle} median (choose the {en_middle} middle value for even size). For each i return {en_goal} as a list in increasing i order. O(n log n).",
    )


def _median_cases(_spec, rng):
    yield [[]]
    yield [[-9, 9]]
    yield [[-20, 17, -2, 8, 0, 0, 0, -7]]
    yield [[-1, -2, -3, -4, -5]]
    for _ in range(6):
        yield [[rng.randint(-30, 30) for _ in range(rng.randint(2, 24))]]


def _median_gold(spec, a):
    suffix, upper, absolute, mode = spec
    ans = []
    for i in range(len(a)):
        section = a[i:] if suffix else a[: i + 1]
        values = sorted(map(abs, section)) if absolute else sorted(section)
        m = values[(len(values) - 1 + int(upper)) // 2]
        ans.append((m, sum(max(0, m - x) for x in values), [m, sum(abs(x - m) for x in values)])[mode])
    return ans


def _scc(sink, cycles, absolute, mode):
    boundary = "没有指向其他分量的边" if sink else "没有来自其他分量的边"
    filter_rule = "仅考虑含环分量，自环算环" if cycles else "孤点也可，分量不必有环"
    sign = "绝对值之和" if absolute else "原值之和"
    goal = (
        "最大分数，无则None",
        "得分最高分量中最小的节点号，无则None",
        "所有符合分量的分数列表，按各自最小点号升序",
    )[mode]
    en_direction = "outgoing" if sink else "incoming"
    en_filter = "Require a cycle, loops count." if cycles else "Cycles optional."
    en_score = "absolute weights" if absolute else "weights"
    en_goal = (
        "top score, None if absent",
        "smallest node id among top components, None if absent",
        "scores ordered by smallest node id per component",
    )[mode]
    idx = "u" if sink else "v"
    accumulator = "abs(a[u])" if absolute else "a[u]"
    loops = "    loops = {u for u, v in edges if u == v}\n" if cycles else ""
    gate = " and (len(part) > 1 or u in loops)" if cycles else ""
    result = (
        "return max((x for x in value if x is not None), default=None)",
        "return max((u for u in range(n) if value[u] is not None), key=value.__getitem__, default=None)",
        "return [x for x in value if x is not None]",
    )[mode]
    return _lesson(
        "a, edges",
        f"""    n = len(a)
    g = [[] for _ in a]
    rev = [[] for _ in a]
    for u, v in edges:
        g[u].append(v)
        rev[v].append(u)
    def visit(graph, roots):
        seen = set()
        for s in roots:
            stack = [s]
            part = []
            while stack:
                u = stack.pop()
                if u < 0:
                    part.append(~u)
                elif u not in seen:
                    seen.add(u)
                    stack.append(~u)
                    stack.extend(graph[u])
            if part:
                yield part

    order = [u for part in visit(g, range(n)) for u in part]
    parts = list(visit(rev, reversed(order)))
    group = {{u: j for j, part in enumerate(parts) for u in part}}
    bad = {{group[{idx}] for u, v in edges if group[u] != group[v]}}
{loops}    value = [None] * n
    for j, part in enumerate(parts):
        u = min(part)
        if j not in bad{gate}:
            value[u] = sum({accumulator} for u in part)
    {result}
""",
        f"有向图点号0到len(a)-1，整数点权a和边表edges中的(u,v)。选取{boundary}的强连通分量，{filter_rule}。分数取分量内点权{sign}。返回{goal}。点边各至多10万。",
        f"将有向边edges（u到v）对应的图缩点。点权数组a为整数且从0编号。找{boundary}的强连通块，{filter_rule}。块价为其点权{sign}。要得到{goal}，要求线性时间。",
        f"按能相互到达划分最大点集，给整数权a和弧表edges，点号从0起。保留{boundary}的分量，{filter_rule}。用点权{sign}打分。求{goal}。规模10万。",
        f"Directed edges (u,v), integer weights a, ids 0..len(a)-1. Keep SCCs with no {en_direction} external arcs. {en_filter} Score by sum of {en_score}. Return {en_goal}. Linear time.",
    )


def _scc_cases(_spec, rng):
    yield [[], []]
    yield [[-1, 2, 1], []]
    yield [[-2, 2, 4, 0], [[0, 0], [0, 2], [1, 2], [2, 1], [1, 3], [3, 3]]]
    yield [[2, -4, 2, 3, -5], [[0, 1], [1, 0], [2, 3], [3, 4], [4, 2]]]
    for _ in range(7):
        n = rng.randint(2, 9)
        yield [
            [rng.randint(-4, 4) for _ in range(n)],
            [[rng.randrange(n), rng.randrange(n)] for _ in range(rng.randint(1, n * 2))],
        ]


def _scc_gold(spec, a, edges):
    sink, cycles, absolute, mode = spec
    n = len(a)
    reach = [{u} for u in range(n)]
    for _ in range(n):
        for u, v in edges:
            reach[u].update(reach[v])
    hits = []
    for i in range(n):
        group = {j for j in reach[i] if i in reach[j]}
        if i != min(group):
            continue
        if cycles and not any(u in group and v in group for u, v in edges):
            continue
        if sink and reach[i] - group:
            continue
        if not sink and any(i in reach[j] and j not in group for j in range(n)):
            continue
        hits.append((i, sum(abs(a[j]) if absolute else a[j] for j in group)))
    if mode == 2:
        return [score for _, score in hits]
    if not hits:
        return None
    score = max(v for _, v in hits)
    return min(i for i, v in hits if v == score) if mode else score


def _palindrome(even, fold, longer, mode):
    parity = "偶" if even else "奇"
    center = "第i个字符前的空隙" if even else "第i个字符"
    length = "至少" if longer else "至多"
    case = "忽略大小写" if fold else "区分大小写"
    goal = (
        "返回总个数",
        "返回各段长度之和",
        f"按i从0到n-1返回以{center}为中心的个数列表",
    )[mode]
    en_case = "Ignore case." if fold else "Case sensitive."
    en_parity = "even" if even else "odd"
    en_center = "the gap before character i" if even else "character i"
    en_length = "at least" if longer else "at most"
    en_goal = (
        "their count",
        "the sum of their lengths",
        f"counts centered on {en_center}, as a list for i=0..n-1",
    )[mode]
    norm = "    s = s.lower()\n" if fold else ""
    base = 0 if even else 1
    delta = " - 1" if even else ""
    shift = " + 1" if even else ""
    lo_hi = (
        ("(k + 1) // 2, r" if even else "(k + 2) // 2, r")
        if longer
        else ("1, min(k // 2, r)" if even else "1, min((k + 1) // 2, r)")
    )
    measure = ("count", "count * (lo + hi)" if even else "count * (lo + hi - 1)", "count")[mode]
    answer = "ans" if mode == 2 else "sum(ans)"
    return _lesson(
        "s, k",
        f"""{norm}    n = len(s)
    radius = [0] * n
    left, right = 0, -1
    ans = []
    for i in range(n):
        r = {base} if i > right else min(radius[left + right - i{shift}], right - i + 1)
        while i - r{delta} >= 0 and i + r < n and s[i-r{delta}] == s[i+r]:
            r += 1
        radius[i] = r
        if i + r - 1 > right:
            left, right = i - r + 1{delta}, i + r - 1
        lo, hi = {lo_hi}
        count = max(0, hi - lo + 1)
        ans.append({measure})
    return {answer}
""",
        f"英文字母串s长n，k为正整数。{case}，统计长度{length}k的非空{parity}数长回文子串，按位置区分并允许重叠。{goal}。要求O(n)。",
        f"在s中找正读反读一致的连续片段。英文字母{case}。只算长度为{parity}数且{length}k的非空片段，k≥1。不同起止位置分开算。{goal}，须线性时间，n为串长。",
        f"线性回文统计。给英文字符串s和正整数k。查找非空{parity}长度回文，长度{length}k，{case}，相同内容按出现次数计。{goal}，n=len(s)。",
        f"English letters s, n=len(s), k>=1. {en_case} Count occurrences of nonempty palindromic substrings of {en_parity} length {en_length} k, including overlaps. Return {en_goal}. Use O(n) time.",
    )


def _palindrome_cases(_spec, rng):
    yield ["", 1]
    yield ["A", 2]
    yield ["AbbA", 2]
    yield ["aAaAaa", 3]
    yield ["racecar", 9]
    yield ["abcbabcbac", 4]
    for _ in range(8):
        yield ["".join(rng.choices("abAB", k=rng.randint(2, 17))), rng.randint(1, 10)]


def _palindrome_gold(spec, s, k):
    even, fold, longer, mode = spec
    counts = [0] * len(s)
    total = 0
    for left, right in combinations(range(len(s) + 1), 2):
        length = right - left
        if (length % 2 == 0) != even:
            continue
        if length != k and (length > k) != longer:
            continue
        text = s[left:right]
        if fold:
            text = text.upper()
        if text == text[::-1]:
            total += length
            counts[(left + right) // 2] += 1
    return (sum(counts), total, counts)[mode]


_FAMILIES = {
    "digit_frequency_dp": (_digit, _digit_cases, _digit_gold),
    "dictionary_trie": (_trie, _trie_cases, _trie_gold),
    "alignment_cost": (_edit, _edit_cases, _edit_gold),
    "ancestor_lift": (_lift, _lift_cases, _lift_gold),
    "tree_reroot": (_reroot, _reroot_cases, _reroot_gold),
    "subset_zeta": (_zeta, _zeta_cases, _zeta_gold),
    "color_deque": (_color, _color_cases, _color_gold),
    "capacity_search": (_capacity, _capacity_cases, _capacity_gold),
    "interval_profit": (_interval, _interval_cases, _interval_gold),
    "constrained_permutations": (_permute, _permute_cases, _permute_gold),
    "running_median": (_median, _median_cases, _median_gold),
    "component_boundary": (_scc, _scc_cases, _scc_gold),
    "palindrome_radius": (_palindrome, _palindrome_cases, _palindrome_gold),
}


def _tasks():
    for name, (build, _, _) in _FAMILIES.items():
        for spec in product((False, True), (False, True), (False, True), range(3)):
            prompts, source = build(*spec)
            yield name, spec, prompts, source


def samples(heldout=False, *, held_out=None):
    """Yield training triples only. No task from this set belongs to evaluation."""
    if heldout or held_out:
        return
    for name, _, prompts, source in _tasks():
        for q in prompts:
            yield q, source, name


@lru_cache(maxsize=1)
def _catalog():
    return {src: (name, spec) for name, spec, _, src in _tasks()}


def examples(program, seed=412):
    """Return JSON-compatible argument lists and independent expected values."""
    try:
        name, spec = _catalog()[program]
    except KeyError:
        raise ValueError("unknown algorithm lesson solution") from None
    _, cases, oracle = _FAMILIES[name]
    rng = Random(seed)
    rows = cases(spec, rng)
    return [(args, oracle(spec, *args)) for args in rows]
