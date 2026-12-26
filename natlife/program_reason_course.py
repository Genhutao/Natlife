"""Independent teaching problems for compositional revision.

No benchmark or oracle is imported here. Each lesson asks about a stream
derived from a data structure, a predicate, a projection and a reduction.
All implementations and their natural-language descriptions stay in training.
The pilot reserves complete tuples of choices, not just alternate wordings.
"""

from __future__ import annotations

from itertools import product

# Description, alternate description, straight-line or stateful construction.
STREAMS = (
    ("整数列表 xs 中的每个数", "逐个取出整数数组 xs 的元素", "values = xs"),
    (
        "整数数组 xs 中每对相邻元素的后项减前项",
        "整数序列 xs 的相邻变化量，按后值减前值",
        """values = []
for i in range(1, len(xs)):
    values.append(xs[i] - xs[i - 1])""",
    ),
    (
        "整数列表 xs 的每个非空前缀的和",
        "从头扫描整数序列 xs，记录每次累加后的总和",
        """values = []
current = 0
for z in xs:
    current += z
    values.append(current)""",
    ),
    (
        "整数列表 xs 中各元素截至该位置出现的次数",
        "按顺序读入 xs，记录每个整数是第几次出现",
        """values = []
freq = {}
for z in xs:
    freq[z] = freq.get(z, 0) + 1
    values.append(freq[z])""",
    ),
    (
        "整数数组 xs 中每对相邻项之和",
        "按先后顺序计算整数序列 xs 所有相邻两数的和",
        """values = []
for i in range(1, len(xs)):
    values.append(xs[i] + xs[i - 1])""",
    ),
    (
        "整数数组 xs 的非空前缀最大值",
        "扫描整数数组 xs，记录含当前元素的历史最大值",
        """values = []
for z in xs:
    if values:
        values.append(max(values[-1], z))
    else:
        values.append(z)""",
    ),
    (
        "整数矩阵 xs 每一行的和",
        "从上到下分别求整数二维表 xs 的行和",
        """values = []
for row in xs:
    values.append(sum(row))""",
    ),
    (
        "整数区间表 xs 中各闭区间包含的整数个数",
        "读入 xs 的每一对整数左右端点，计算包含端点的区间内有多少个整数",
        """values = []
for left, right in xs:
    values.append(right - left + 1)""",
    ),
    (
        "字符串 xs 中连续相同字符的各段长度",
        "把字符串 xs 按相邻相同字符分段，记录每段的长度",
        """values = []
for i in range(len(xs)):
    if i and xs[i] == xs[i - 1]:
        values[-1] += 1
    else:
        values.append(1)""",
    ),
    (
        "由整数序列 xs 的每一项结尾的严格递增子序列的最长长度",
        "对整数列表 xs 的每一位置，求必须以该位置收尾的最长严格上升子序列长度",
        """values = [1] * len(xs)
for i in range(len(xs)):
    for j in range(i):
        if xs[j] < xs[i]:
            values[i] = max(values[i], values[j] + 1)""",
    ),
    (
        "有向图邻接表 xs 中按顶点编号排列的入度，所有邻居均为从零开始的合法编号",
        "给出从零编号的有向图出邻居列表 xs，逐个顶点计算有多少条边指向它",
        """values = [0] * len(xs)
for row in xs:
    for v in row:
        values[v] += 1""",
    ),
    (
        "整数序列 xs 中每项与上次出现相同值的位置距离，第一次出现记零",
        "按次序扫描整数列表 xs，记录每个值距上次出现的下标差，未出现过记作零",
        """values = []
last = {}
for i, z in enumerate(xs):
    values.append(i - last.get(z, i))
    last[z] = i""",
    ),
    (
        "整数列表 xs 中每一项向左最近的严格更大元素的下标，缺失记作负一",
        "从零计数，对整数数组 xs 的每项找其左边第一个更大值的位置，找不到记为 -1",
        """values = []
stack = []
for i in range(len(xs)):
    while stack and xs[stack[-1]] <= xs[i]:
        stack.pop()
    values.append(stack[-1] if stack else -1)
    stack.append(i)""",
    ),
    (
        "有向图邻接表 xs 中按顶点编号排列的从零号点出发的最短边数，不可达记 -1，图非空",
        "在从零编号的非空无权图出邻居表 xs 上，记录零号点到每个点最少经过的边数，无法到达记负一",
        """values = [-1] * len(xs)
values[0] = 0
queue = [0]
for u in queue:
    for v in xs[u]:
        if values[v] == -1:
            values[v] = values[u] + 1
            queue.append(v)""",
    ),
)
FILTERS = (
    ("不小于 k", "至少为 k", "x >= k"),
    ("小于 k", "严格低于 k", "x < k"),
    ("不等于 k", "与 k 不相同", "x != k"),
    ("绝对值大于 k", "与零的距离超过 k", "abs(x) > k"),
    ("与 k 同奇偶", "减去 k 是偶数", "(x - k) % 2 == 0"),
)
PROJECTIONS = (
    ("保留原值", "数字本身不变", "x"),
    ("取平方", "替换成自身乘自身", "x * x"),
    ("取绝对值", "改成到零的距离", "abs(x)"),
    ("每项减去 k", "用各项与 k 的有符号差代替", "x - k"),
)
REDUCTIONS = (
    (
        "返回这些数的总和，空时为零",
        "加在一起，没剩下任何值就返回 0",
        "return sum(chosen)",
    ),
    (
        "返回最大值，空时为零",
        "求其中最大的一个，空集返回 0",
        "return max(chosen) if chosen else 0",
    ),
    (
        "返回最小值，空时为零",
        "求其中最小的一个，空集返回 0",
        "return min(chosen) if chosen else 0",
    ),
    ("依原顺序返回列表", "按出现次序组成数组返回", "return chosen"),
    ("返回不同结果的个数", "去重后返回还剩多少个数", "return len(set(chosen))"),
)


def partitions(pilot):
    return (
        (5, 3, 3, 4)
        if pilot
        else tuple(map(len, (STREAMS, FILTERS, PROJECTIONS, REDUCTIONS)))
    )


def held(plan):
    stream, predicate, value, aggregate = plan
    # A deterministic interaction split. Every atomic concept remains represented.
    return (stream + 2 * predicate + 3 * value + aggregate) % 7 == 0


def plans(pilot, *, reserve=False):
    for plan in product(*(range(n) for n in partitions(pilot))):
        if held(plan) == reserve:
            yield plan


def wording(plan, style):
    i, j, k, m = plan
    stream, predicate, value, aggregate = (
        STREAMS[i],
        FILTERS[j],
        PROJECTIONS[k],
        REDUCTIONS[m],
    )
    if style == 0:
        return f"实现 solve(xs,k)，k 是整数。先生成序列，依次取{stream[0]}。只保留{predicate[0]}的项。对筛选后的每一项{value[0]}。{aggregate[0]}。"
    if style == 1:
        return f"编写 solve(xs,k)。{stream[1]}。仅选出其中{predicate[1]}的数，整数参数为 k。选出后{value[1]}。{aggregate[1]}。"
    if style == 2:
        return f"在 solve(xs,k) 中，先求{stream[0]}，再筛选。保留条件为{predicate[1]}。然后按项{value[1]}。最后{aggregate[0]}。"
    raise ValueError("unknown description style")


def teaching_program(plan):
    if held(plan):
        raise ValueError("reserved composition has no training implementation")
    i, j, k, m = plan
    source = (
        STREAMS[i][2]
        + "\nchosen = []\nfor x in values:\n    if "
        + FILTERS[j][2]
        + ":\n        chosen.append("
        + PROJECTIONS[k][2]
        + ")\n"
        + REDUCTIONS[m][2]
    )
    return "def solve(xs, k):\n" + "\n".join(
        "    " + line for line in source.splitlines()
    )


def additions(pilot):
    for plan in plans(pilot):
        code = teaching_program(plan)
        for style in range(3):
            yield wording(plan, style), code, "reason_course"
    if pilot:
        return
    # Independent elementary path curricula. Their combination sets stay excluded.
    from . import program_general_course as paths
    from . import program_semantic_course as resources

    for text, fields in paths.corpus(copies=7)[1]:
        yield text, paths.elementary(fields), "elementary_paths"
    for text, fields in resources.corpus(91811, 7):
        yield text, resources.teaching_program(fields), "elementary_resources"
