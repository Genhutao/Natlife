"""Instruction-to-function practice. Keep evaluation functions out of this file."""

from .curriculum import example, write

SYSTEM = "用 Python 3 编写函数 solve，只返回可运行的代码。"
EXERCISES = [
    (
        "非空整数列表 a 求最大连续子数组和",
        "a",
        "best = cur = a[0]\nfor x in a[1:]:\n    cur = max(x, cur + x)\n    best = max(best, cur)\nreturn best",
    ),
    (
        "求整数列表 a 的前缀和，包含初始的零",
        "a",
        "p = [0]\nfor x in a:\n    p.append(p[-1] + x)\nreturn p",
    ),
    (
        "计算整数列表 a 中和等于 k 的连续片段个数",
        "a, k",
        "freq = {0: 1}\np = ans = 0\nfor x in a:\n    p += x\n    ans += freq.get(p - k, 0)\n    freq[p] = freq.get(p, 0) + 1\nreturn ans",
    ),
    (
        "数组 a 每个位置右侧第一个更大的值，没有则用 -1",
        "a",
        "ans = [-1] * len(a)\nstack = []\nfor i, x in enumerate(a):\n    while stack and a[stack[-1]] < x:\n        ans[stack.pop()] = x\n    stack.append(i)\nreturn ans",
    ),
    (
        "返回字符串 s 无重复字符的最长子串长度",
        "s",
        "last = {}\nl = ans = 0\nfor r, c in enumerate(s):\n    l = max(l, last.get(c, -1) + 1)\n    last[c] = r\n    ans = max(ans, r - l + 1)\nreturn ans",
    ),
    (
        "统计列表 a 中各个数字的出现次数，返回字典",
        "a",
        "d = {}\nfor x in a:\n    d[x] = d.get(x, 0) + 1\nreturn d",
    ),
    (
        "判断字符串 s 和 t 是否为字母异位词",
        "s, t",
        "from collections import Counter\nreturn Counter(s) == Counter(t)",
    ),
    ("判断 s 是否是 t 的子序列", "s, t", "it = iter(t)\nreturn all(c in it for c in s)"),
    (
        "计算字符串 s 和 t 的编辑距离",
        "s, t",
        "dp = list(range(len(t) + 1))\nfor i, x in enumerate(s, 1):\n    row = [i]\n    for j, y in enumerate(t, 1):\n        row.append(min(row[-1] + 1, dp[j] + 1, dp[j-1] + (x != y)))\n    dp = row\nreturn dp[-1]",
    ),
    (
        "给出列表 a 的最长严格递增子序列长度",
        "a",
        "from bisect import bisect_left\nb = []\nfor x in a:\n    i = bisect_left(b, x)\n    if i == len(b):\n        b.append(x)\n    else:\n        b[i] = x\nreturn len(b)",
    ),
    (
        "有序整数数组 a 中第一个不小于 k 的下标，没找到返回长度",
        "a, k",
        "l, r = 0, len(a)\nwhile l < r:\n    mid = (l + r) // 2\n    if a[mid] < k:\n        l = mid + 1\n    else:\n        r = mid\nreturn l",
    ),
    (
        "求非负整数 n 的整数平方根，向下取整",
        "n",
        "l, r = 0, n + 1\nwhile l + 1 < r:\n    m = (l + r) // 2\n    if m * m <= n:\n        l = m\n    else:\n        r = m\nreturn l",
    ),
    (
        "给定数组 a，返回按升序排列的最小的 k 个数",
        "a, k",
        "from heapq import nsmallest\nreturn nsmallest(k, a)",
    ),
    (
        "列表 a 的每个宽度为 k 的滑动窗口内最大值",
        "a, k",
        "from collections import deque\nq = deque()\nans = []\nfor i, x in enumerate(a):\n    while q and q[0] <= i - k:\n        q.popleft()\n    while q and a[q[-1]] <= x:\n        q.pop()\n    q.append(i)\n    if i >= k - 1:\n        ans.append(a[q[0]])\nreturn ans",
    ),
    (
        "计算无权图邻接表 g 从节点 s 出发到其他点的最短距离，不可达用 -1",
        "g, s",
        "from collections import deque\nd = [-1] * len(g)\nd[s] = 0\nq = deque([s])\nwhile q:\n    u = q.popleft()\n    for v in g[u]:\n        if d[v] == -1:\n            d[v] = d[u] + 1\n            q.append(v)\nreturn d",
    ),
    (
        "从正整数列表 a 选取最少硬币凑出 k，可以重复选，无法凑返回 -1",
        "a, k",
        "dp = [0] + [k + 1] * k\nfor x in a:\n    for i in range(x, k + 1):\n        dp[i] = min(dp[i], dp[i - x] + 1)\nreturn dp[k] if dp[k] <= k else -1",
    ),
    (
        "合并列表 a 中的重叠闭区间，返回有序列表",
        "a",
        "ans = []\nfor l, r in sorted(a):\n    if ans and ans[-1][1] >= l:\n        ans[-1][1] = max(ans[-1][1], r)\n    else:\n        ans.append([l, r])\nreturn ans",
    ),
    (
        "给定字符串 s，判断其中三种括号是否匹配",
        "s",
        "pairs = {')': '(', ']': '[', '}': '{'}\nstack = []\nfor c in s:\n    if c in pairs:\n        if not stack or stack.pop() != pairs[c]:\n            return False\n    elif c in pairs.values():\n        stack.append(c)\nreturn not stack",
    ),
    (
        "返回字符串 s 中每个字符出现的次数",
        "s",
        "from collections import Counter\nreturn dict(Counter(s))",
    ),
    ("非空整数数组 a 去重并升序排序", "a", "return sorted(set(a))"),
    ("反转字符串 s", "s", "return s[::-1]"),
    ("将矩阵 a 转置为嵌套列表", "a", "return [list(row) for row in zip(*a)]"),
    ("按首次出现顺序去重整数列表 a", "a", "return list(dict.fromkeys(a))"),
    ("计算两个整数 a,b 的最大公约数", "a, b", "while b:\n    a, b = b, a % b\nreturn abs(a)"),
    ("求整数 n 的阶乘", "n", "ans = 1\nfor i in range(2, n + 1):\n    ans *= i\nreturn ans"),
    (
        "返回斐波那契数列第 n 项，从 0 开始",
        "n",
        "a, b = 0, 1\nfor _ in range(n):\n    a, b = b, a + b\nreturn a",
    ),
    (
        "在非空列表 a 中找只出现一次的元素，其他各出现两次",
        "a",
        "ans = 0\nfor x in a:\n    ans ^= x\nreturn ans",
    ),
    (
        "整数数组 a 中找两数和为 k 的一对下标，不存在返回空列表",
        "a, k",
        "seen = {}\nfor i, x in enumerate(a):\n    if k - x in seen:\n        return [seen[k - x], i]\n    seen[x] = i\nreturn []",
    ),
    (
        "给定价格数组 a，只允许一次买入卖出，最大利润是多少",
        "a",
        "best = 0\nlow = float('inf')\nfor x in a:\n    low = min(low, x)\n    best = max(best, x - low)\nreturn best",
    ),
    (
        "给定价格数组 a，不限次数交易，不同时持有多股的最大利润",
        "a",
        "return sum(max(0, y - x) for x, y in zip(a, a[1:]))",
    ),
]


def rows():
    for task, args, body in EXERCISES:
        answer = f"def solve({args}):\n    " + body.replace("\n", "\n    ")
        compile(answer, "<practice>", "exec")
        for pattern in (
            "请用 Python 3 实现函数 solve，按题目变量顺序传参，只输出完整代码。{}",
            "Python 编程题，{}。",
            "用 Python 写一个函数，{}。",
            "{}，请给出 Python 实现。",
        ):
            yield example(pattern.format(task), answer, "python", SYSTEM)


if __name__ == "__main__":
    write("python_practice.jsonl", rows())
