"""Contrastive programming practice. No task lookup or generated answers during inference."""

from .curriculum import example, write
from .python_practice import EXERCISES, SYSTEM

# Each pair links two independent descriptions with a hand-written, testable implementation.
# The final two fields are small fixtures for author review, never part of a prompt.
ALGORITHMS = [
    (
        "给定整数数组 a，计算严格逆序对数量，规模较小。",
        "列表 a 中前面的数比后面的大，这样的组合共有几个？",
        "a",
        """from bisect import bisect_left, insort
b = []
ans = 0
for x in reversed(a):
    ans += bisect_left(b, x)
    insort(b, x)
return ans""",
        ([3, 1, 3, 2],),
        3,
    ),
    (
        "给定非空整数数组 a 和正整数 k，求长度恰好为 k 的连续子数组的最大和。",
        "整数序列 a 里相邻 k 项之和最高是多少？",
        "a, k",
        """cur = best = sum(a[:k])
for i in range(k, len(a)):
    cur += a[i] - a[i-k]
    best = max(best, cur)
return best""",
        ([-1, 2, 3, -2], 2),
        5,
    ),
    (
        "给定非负数组 a 和整数 k，返回总和不超过 k 的最长连续段长度。",
        "在价格清单 a 里连续购物不超过预算 k，最多可买多少件？",
        "a, k",
        """left = total = ans = 0
for i, x in enumerate(a):
    total += x
    while left <= i and total > k:
        total -= a[left]
        left += 1
    ans = max(ans, i - left + 1)
return ans""",
        ([1, 4, 1, 2, 3], 4),
        2,
    ),
    (
        "给定整数数组 a，返回每项左边最近的严格较小元素下标，没有用 -1。",
        "柱高列表 a 中每根柱子左侧最近的更矮柱子的索引，不存在返回 -1。",
        "a",
        """stack = []
ans = []
for i, x in enumerate(a):
    while stack and a[stack[-1]] >= x:
        stack.pop()
    ans.append(stack[-1] if stack else -1)
    stack.append(i)
return ans""",
        ([3, 3, 4, 1],),
        [-1, -1, 1, -1],
    ),
    (
        "给定柱高数组 a，求一维凹槽下雨后能存水的体积。",
        "返回高度数组 a 每个位置左右两端最高值中较低者减去自身高度的总和。",
        "a",
        """left, right = 0, len(a)-1
lo = hi = ans = 0
while left <= right:
    if a[left] <= a[right]:
        lo = max(lo, a[left])
        ans += lo - a[left]
        left += 1
    else:
        hi = max(hi, a[right])
        ans += hi - a[right]
        right -= 1
return ans""",
        ([3, 1, 0, 2],),
        3,
    ),
    (
        "给定整数列表 a 和闭区间 lo,hi，求落在区间里的元素个数。",
        "有多少个数组 a 中的数不小于 lo 且不大于 hi？",
        "a, lo, hi",
        """return sum(lo <= x <= hi for x in a)""",
        ([3, -1, 4, 2], 2, 3),
        2,
    ),
    (
        "已排序数组 a，返回所有 lo 到 hi 之间的值构成的切片，包括端点。",
        "升序整数序列 a 中提取闭区间 [lo,hi] 内元素，允许重复。",
        "a, lo, hi",
        """from bisect import bisect_left, bisect_right
return a[bisect_left(a, lo):bisect_right(a, hi)]""",
        ([0, 2, 2, 3, 4], 2, 3),
        [2, 2, 3],
    ),
    (
        "给定字符串 s 和 t，返回 s 中 t 的所有异位词起点。",
        "在 s 里找到与 t 等长且字符频次一致的子串，按升序返回起始下标。",
        "s, t",
        """from collections import Counter
need = Counter(t)
window = Counter()
ans = []
for i, c in enumerate(s):
    window[c] += 1
    if i >= len(t):
        window[s[i-len(t)]] -= 1
    if window == need:
        ans.append(i - len(t) + 1)
return ans""",
        ("abaa", "ab"),
        [0, 1],
    ),
    (
        "字符串 s 与 t 最长公共子序列长度。",
        "对两个字符串 s,t 均可删除任意个字符，能得到的最长相同序列有多长？",
        "s, t",
        """dp = [0] * (len(t)+1)
for x in s:
    row = [0]
    for j, y in enumerate(t):
        row.append(dp[j]+1 if x == y else max(dp[j+1], row[-1]))
    dp = row
return dp[-1]""",
        ("abcde", "ace"),
        3,
    ),
    (
        "字符串 s 和模式 p，问 p 是否为 s 的前缀，问号可代表任意一个字符。",
        "判断含单字符通配符 ? 的 p 能否匹配文本 s 的开头，按 s,p 顺序传参。",
        "s, p",
        """return len(s) >= len(p) and all(y == '?' or x == y for x, y in zip(s, p))""",
        ("abc", "?b"),
        True,
    ),
    (
        "给定字符串 s 和字典列表 words，判断 s 是否能被分成若干字典单词，允许复用。",
        "能否用 words 中的词反复拼成字符串 s？参数 s,words。",
        "s, words",
        """dp = [True] + [False] * len(s)
for i in range(len(s)):
    if dp[i]:
        for w in words:
            if s.startswith(w, i):
                dp[i+len(w)] = True
return dp[-1]""",
        ("ababcd", ["ab", "cd"]),
        True,
    ),
    (
        "给定字符串 s 和单词列表 words，返回所有在 s 中出现过的单词，保持原顺序。",
        "按列表顺序筛出作为 s 连续子串的 words 成员。",
        "s, words",
        """return [w for w in words if w in s]""",
        ("abc", ["c", "x", "ab"]),
        ["c", "ab"],
    ),
    (
        "给定非空整数矩阵 h，求从左上到右下的最小路径和，只能向右或向下。",
        "网格 h 中每个格子的费用给定，走右和下到达对角终点最少花多少钱？",
        "h",
        """dp = [float('inf')] * len(h[0])
dp[0] = 0
for row in h:
    for j, x in enumerate(row):
        dp[j] = x + min(dp[j], dp[j-1] if j else float('inf'))
return dp[-1]""",
        ([[1, 2], [2, 1]],),
        4,
    ),
    (
        "给定二维 0/1 矩阵 h，返回由 1 组成的四邻接连通块个数。",
        "地图 h 上 1 是陆地，0 是水，只有上下左右相接才相连。一共多少岛？",
        "h",
        """seen = set()
ans = 0
for i, row in enumerate(h):
    for j, x in enumerate(row):
        if x and (i, j) not in seen:
            ans += 1
            todo = [(i, j)]
            while todo:
                r, c = todo.pop()
                if 0 <= r < len(h) and 0 <= c < len(row) and h[r][c] and (r, c) not in seen:
                    seen.add((r, c))
                    todo.extend([(r-1,c),(r+1,c),(r,c-1),(r,c+1)])
return ans""",
        ([[1, 0], [0, 1]],),
        2,
    ),
    (
        "给定价格数组 a，每次卖出支付手续费 k，允许多笔交易但不能同时持有多股。求最大利润。",
        "股票交易价格为 a，卖出扣 k，次数无限制且只能持一股，最多获利多少？",
        "a, k",
        """cash, hold = 0, float('-inf')
for x in a:
    cash, hold = max(cash, hold + x - k), max(hold, cash - x)
return cash""",
        ([1, 3, 2, 8, 4, 9], 2),
        8,
    ),
    (
        "给定整数列表 a，间隔至少一项选若干个数，求最大收益，可以不选。",
        "一排房间金额 a，不能取相邻房间的钱，求可取的最大总额。",
        "a",
        """prev = best = 0
for x in a:
    prev, best = best, max(best, prev + x)
return best""",
        ([2, 7, 9, 3, 1],),
        12,
    ),
    (
        "给定正整数数组 a 和整数 k，找到能在 k 小时内吃完所有堆的最小整数速度，每小时只能吃一堆，k 至少等于堆数。",
        "每堆任务量为 a，每小时只处理一堆，限时 k 小时。恰能完成所需的最低整速是多少？",
        "a, k",
        """lo, hi = 1, max(a)
while lo < hi:
    mid = (lo + hi) // 2
    if sum((x + mid - 1) // mid for x in a) <= k:
        hi = mid
    else:
        lo = mid + 1
return lo""",
        ([3, 6, 7, 11], 8),
        4,
    ),
    (
        "给定正整数数组 a，按顺序连乘，返回每个位置除自身以外元素的乘积。",
        "列表 a 各位置的其余元素乘积，不能用除法。",
        "a",
        """ans = [1] * len(a)
p = 1
for i, x in enumerate(a):
    ans[i] = p
    p *= x
p = 1
for i in reversed(range(len(a))):
    ans[i] *= p
    p *= a[i]
return ans""",
        ([1, 2, 3],),
        [6, 3, 2],
    ),
]


def solutions():
    for a, b, args, body, inputs, expected in ALGORITHMS:
        yield a, b, "def solve(" + args + "):\n    " + body.replace("\n", "\n    "), inputs, expected


def rows():
    for a, b, code, _, _ in solutions():
        compile(code, "<training-example>", "exec")
        for question in (
            "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。" + a,
            "用 Python 写函数，" + b,
            b + "请给出 Python 3 代码，只返回 solve 函数。",
        ):
            yield example(question, code, "algorithm", SYSTEM)
    for task, args, body in EXERCISES:
        yield example(
            "请用 Python 3 解答。" + task,
            "def solve(" + args + "):\n    " + body.replace("\n", "\n    "),
            "replay",
            SYSTEM,
        )


if __name__ == "__main__":
    write("algorithm.jsonl", rows())
