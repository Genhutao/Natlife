"""Multiple objectives for the same signature, replaying earlier algorithms with precise contracts."""

from .algorithm_practice import solutions
from .curriculum import example, write
from .python_practice import EXERCISES, SYSTEM

NEW = [
    (
        "给定整数数组 a 和正整数 k，最大化长度至少为 k 的连续子数组之和，k 不大于数组长度。",
        "a, k",
        """from itertools import accumulate
p = [0] + list(accumulate(a))
best = p[k]
low = 0
for i in range(k, len(p)):
    low = min(low, p[i-k])
    best = max(best, p[i]-low)
return best""",
        ([-2, 1, 3, -1], 2),
        4,
    ),
    (
        "给定任意整数数组 a 和正整数 k，计算元素和能被 k 整除的连续子数组个数。",
        "a, k",
        """freq = {0:1}
ans = total = 0
for x in a:
    total = (total+x) % k
    ans += freq.get(total, 0)
    freq[total] = freq.get(total, 0)+1
return ans""",
        ([4, 5, 0, -2, -3, 1], 5),
        7,
    ),
    (
        "给定整数数组 a 和阈值 k，判断是否有两个不同位置的数之差的绝对值等于 k，k 非负。",
        "a, k",
        """seen = set()
for x in a:
    if x-k in seen or x+k in seen:
        return True
    seen.add(x)
return False""",
        ([1, 4, 9], 5),
        True,
    ),
    (
        "给定非空数组 a 和正整数 k，允许每步向右跳一到 k 格，从头跳到末尾求经过数字总和的最大值。",
        "a, k",
        """from collections import deque
q = deque([0])
dp = [a[0]]
for i in range(1, len(a)):
    while q[0] < i-k:
        q.popleft()
    dp.append(a[i]+dp[q[0]])
    while q and dp[q[-1]] <= dp[i]:
        q.pop()
    q.append(i)
return dp[-1]""",
        ([1, -1, -2, 4, -7, 3], 2),
        7,
    ),
    (
        "给定整数数组 a 和正整数 k，返回数组按升序排列后的第 k 小元素。",
        "a, k",
        """from heapq import nsmallest
return nsmallest(k, a)[-1]""",
        ([5, 3, 1, 1], 3),
        3,
    ),
    (
        "给定股票价格 a，每次卖出后要冷却 k 天不能买入，交易次数不限，持股量不超过一，求最大利润。",
        "a, k",
        """cash = [0]
hold = float('-inf')
for i, price in enumerate(a):
    cash.append(max(cash[-1], hold + price))
    hold = max(hold, cash[max(0,i-k)] - price)
return cash[-1]""",
        ([1, 2, 3, 0, 2], 1),
        3,
    ),
    (
        "给定股票价格数组 a 和整数 k，只做一次买入与一次卖出，持有天数至少 k，不能获利时返回零。",
        "a, k",
        """low = float('inf')
ans = 0
for i in range(k, len(a)):
    low = min(low, a[i-k])
    ans = max(ans, a[i]-low)
return ans""",
        ([2, 7, 1, 8], 2),
        6,
    ),
    (
        "给定非负整数数组 a 和正整数 k，求选出恰好 k 个不相邻元素的最大总和，保证可行。",
        "a, k",
        """prev = best = [0]+[float('-inf')]*k
for x in a:
    curr = best[:]
    for j in range(1,k+1):
        curr[j] = max(best[j], prev[j-1]+x)
    prev, best = best, curr
return best[k]""",
        ([4, 5, 1, 8, 2], 2),
        13,
    ),
    (
        "给定字符串 s,t，求两个字符串的最长公共连续子串的长度。",
        "s, t",
        """dp = [0]*(len(t)+1)
ans = 0
for x in s:
    for j in range(len(t),0,-1):
        dp[j] = dp[j-1]+1 if x == t[j-1] else 0
        ans = max(ans, dp[j])
return ans""",
        ("abcde", "bcx"),
        2,
    ),
    (
        "给定非空字符串 s 和 t，返回 s 中第一次出现 t 的索引，不存在返回 -1。",
        "s, t",
        """return s.find(t)""",
        ("txxy", "xy"),
        2,
    ),
    (
        "给定字符串 s 和 t，返回能从 s 的字符中构造 t 的最大份数，字符只能用一次，t 非空。",
        "s, t",
        """from collections import Counter
have = Counter(s)
need = Counter(t)
return min(have[c]//need[c] for c in need)""",
        ("aaaabbc", "aba"),
        2,
    ),
    (
        "给定字符串 s 和 p，只允许问号代替任意单个字符，计算 p 在 s 中的匹配起点个数。",
        "s, p",
        """ans = 0
for i in range(len(s)-len(p)+1):
    if all(y == '?' or s[i+j] == y for j,y in enumerate(p)):
        ans += 1
return ans""",
        ("aaaab", "a?"),
        4,
    ),
    (
        "给定字符串 s 和单词表 words，找出 s 中首次出现位置最靠左的单词，平手取列表第一个，没有则返回空串。",
        "s, words",
        """pos = len(s)+1
ans = ''
for w in words:
    i = s.find(w)
    if 0 <= i < pos:
        pos = i
        ans = w
return ans""",
        ("ababc", ["bc", "aba", "ab"]),
        "aba",
    ),
    (
        "给定二维非负矩阵 h，求从左上到右下的路径中最小化路径最高格的高度，允许四邻接移动。",
        "h",
        """from heapq import heappop, heappush
q = [(h[0][0],0,0)]
seen = set()
while q:
    cost,i,j = heappop(q)
    if (i,j) in seen:
        continue
    seen.add((i,j))
    if i == len(h)-1 and j == len(h[0])-1:
        return cost
    for r,c in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
        if 0 <= r < len(h) and 0 <= c < len(h[0]):
            heappush(q,(max(cost,h[r][c]),r,c))""",
        ([[0, 7], [2, 3]],),
        3,
    ),
    (
        "给定数组 a，返回每项右侧严格小于它的元素数列表，要求 O(n log n)。",
        "a",
        """from bisect import bisect_left
b = sorted(set(a))
tree = [0]*(len(b)+1)
ans = []
for x in reversed(a):
    i = bisect_left(b,x)
    j = i
    total = 0
    while j:
        total += tree[j]
        j -= j & -j
    ans.append(total)
    j = i+1
    while j < len(tree):
        tree[j] += 1
        j += j & -j
return ans[::-1]""",
        ([5, 2, 6, 1],),
        [2, 1, 1, 0],
    ),
    (
        "给定数组 a 和闭区间端点 lo,hi，计算有多少对下标 i 小于 j 且两元素之和处于区间，要求 O(n log n)。",
        "a, lo, hi",
        """from bisect import bisect_left, bisect_right
b = sorted(a)
ans = 0
for i,x in enumerate(b):
    ans += bisect_right(b, hi-x, i+1)-bisect_left(b, lo-x, i+1)
return ans""",
        ([1, 2, 3, 4], 4, 5),
        3,
    ),
    (
        "给定正整数数组 a，求可以组成三角形的下标三元组数量。",
        "a",
        """b = sorted(a)
ans = 0
for k in range(2,len(b)):
    i,j = 0,k-1
    while i < j:
        if b[i]+b[j] > b[k]:
            ans += j-i
            j -= 1
        else:
            i += 1
return ans""",
        ([2, 2, 3, 4],),
        3,
    ),
    (
        "给定直方图高度数组 a，求两根柱子与横轴能围成的最大盛水面积，高度取较矮者，宽度为两下标差。",
        "a",
        """i,j = 0,len(a)-1
ans = 0
while i < j:
    ans = max(ans,(j-i)*min(a[i],a[j]))
    if a[i] < a[j]:
        i += 1
    else:
        j -= 1
return ans""",
        ([1, 8, 6, 2, 5, 4, 8, 3, 7],),
        49,
    ),
]


def program(args, body):
    return f"def solve({args}):\n    " + body.replace("\n", "\n    ")


def rows():
    def pair(q, code):
        for question in (
            "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。" + q,
            "请只输出 Python 解法。" + q + " 函数命名为 solve。",
        ):
            yield example(question, code, "contrast", SYSTEM)

    for task, args, body, _, _ in NEW:
        code = program(args, body)
        compile(code, "<contrast>", "exec")
        yield from pair(task, code)
        yield example("Python 算法题，" + task, code, "contrast", SYSTEM)
    for task, _, code, _, _ in solutions():
        yield from pair(task, code)
    for task, args, body in EXERCISES:
        yield from pair(task, program(args, body))


if __name__ == "__main__":
    write("algorithm_contrasts.jsonl", rows())
