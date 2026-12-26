"""Training-only paraphrases. The complete held tuples remain excluded."""

from __future__ import annotations

from random import Random

from .program_actions_run import hashed
from .program_reason_course import (
    FILTERS,
    PROJECTIONS,
    REDUCTIONS,
    STREAMS,
    plans,
    teaching_program,
)
from .program_reason_data import training as original

# Unambiguous statements about a single operation. Each choice has several
# expressions which are freely recombined with those for other operations.
READ = (
    (
        "原封不动读取整数向量 xs",
        "直接遍历 xs 这串整数",
        "依次使用 xs 的整数，不加工输入",
        "xs 里放的是一列整数，逐项取数",
    ),
    (
        "从 xs 的第二个数开始，用本项扣掉上一项",
        "沿 xs 向右走一步就记下新数和旧数的差，方向为新减旧",
        "求 xs 的一阶差分，即右邻居减当前数",
        "取整数 xs 每一对紧挨着的数之后者减前者所得的值",
    ),
    (
        "读 xs 时一路累加，每读完一项都写下当时的和",
        "把 xs 开头到每一项为止的数加起来，含这一项",
        "依次求 xs 前一个数、前两个数直到全部数的和",
        "按 xs 各位置记录累计和，不含初始空段",
    ),
    (
        "从左向右看 xs，给每次读到的数写上它自己的出场序号，从一开始",
        "对 xs 的每个数记下它到此时总共来了几次，算上本次",
        "取 xs 当前元素在以它结束的前缀内的频次",
        "扫描 xs，逐项汇报当前数在前面出现的次数再加一",
    ),
    (
        "相邻两个数相加，遍历 xs 的全部这种数对",
        "把 xs 的第一个数和第二个、第二个和第三个依次相加，分别记下来",
        "顺序列出 xs 中长度为二的各个滑窗之和",
        "从第二项起，每个 xs 元素都加上它前一位的数",
    ),
    (
        "取 xs 从开头到各个位置的最高纪录，包括当前位置",
        "从左往右，每读过 xs 的一个数就记下目前见过的最大数",
        "依次记录整数 xs 各非空前缀里的峰值",
        "对 xs 每下标给出截至该处最大的整数",
    ),
    (
        "xs 是一张整数表，按行各自累加得到一列数",
        "将二维数组 xs 的每行分别加起来",
        "计算矩阵 xs 的各行小计，保留行的顺序",
        "对 xs 每一行求和，从首行到末行",
    ),
    (
        "xs 给出若干对有序的整数边界，每对取右边界减左边界再加一",
        "对 xs 的每段整数范围数出有多少个整点，两头都算",
        "为 xs 中的每个闭合区间统计整数点的数量",
        "读 xs 各组起止数，从头数到尾且包括两端，共几个整数",
    ),
    (
        "xs 是一串字符，把相同字符连续出现的每一段计数，段要尽量长",
        "沿文本 xs 走，字符一变就开始新的一组，逐组记长度",
        "把 xs 编成游程，只用每段的字符数",
        "把 xs 的相邻同字符并成组，顺序读取各组大小",
    ),
    (
        "在 xs 的每一下标收尾且严格上升的子序列最多能有多少项，允许跳过中间项",
        "按 xs 中的每个结束位置，依次记下严格递增子序列的最大长度",
        "对 xs 每一项都找以它为末项的最长升序子序列的大小，不允许持平",
        "xs 各下标分别作最后一项，记录严格上升的选取最多能取几个，可连续也可跳",
    ),
    (
        "xs 按零起点编号列着各点的出边终点，依次统计每个点收到多少条入边",
        "把有向图出边列表 xs 里各点编号出现的次数从零号点起排好，编号合法",
        "根据从 0 编号的邻接表 xs，依编号求有向图中各顶点被指向的次数",
        "从有向图 xs 的出邻接表统计每个节点的入度，顶点从零编号",
    ),
    (
        "看 xs 里的数，上一次读到同一个数距今隔了几步，头回遇见填 0",
        "依次拿 xs 各下标减去左侧最近同值项的下标，不存在就写零",
        "对 xs 每个位置，求它到前一次相同元素的索引差，首次记 0",
        "为 xs 的每项记下同值上次出现到本次的距离，新值算零",
    ),
    (
        "对 xs 各位置向前找第一个比本项大的数，返回它的零基位置，找不到填 -1",
        "扫描整数 xs，分别取左侧最近且严格更大的那个数的索引，下标从零算，否则负一",
        "xs 中每项都向左看，遇到严格超过它的数就记录那个位置，从 0 数，没有就记 -1",
        "取 xs 每个位置之前数值更大的最后一个索引，按零起算，不存在是负一",
    ),
    (
        "xs 是非空有向图出边表，从节点 0 到各编号节点最少走几条边，走不到写负一",
        "在按零编号的非空图 xs 上沿出边从起点 0 走，逐点记录最少步数，无路为 -1",
        "无权有向图 xs 按零起编号列出出邻居，非空，求从零出发的各个最短距离，断开记 -1",
        "对非空出邻接表 xs，按编号记录每个点从零号点到达需要的最少边数，不通填负一",
    ),
)
KEEP = (
    (
        "达到 k 或更高",
        "大于等于 k",
        "不低于 k",
        "大于 k 或恰好等于 k",
        "满足 x >= k",
        "在 k 及以上",
        "不比 k 小",
    ),
    ("比 k 小", "达不到 k", "低于 k 且不含 k", "至多为 k 减一", "满足 x < k", "严格小于 k", "不到 k"),
    ("和 k 有区别", "并非 k 本身", "不为 k", "满足 x != k", "大于或者小于 k", "不是 k", "与 k 不等"),
    (
        "去掉正负号之后超过 k",
        "绝对值比 k 大",
        "离零点的距离严格大于 k",
        "满足 abs(x) > k",
        "到 0 的距离大于 k",
        "抹去符号后严格超过 k",
        "忽略符号后的值高于 k",
    ),
    (
        "奇偶性和 k 一样",
        "和 k 的差能被二整除",
        "和 k 都是奇数或都是偶数",
        "除以 2 与 k 余数相同",
        "与 k 相加得到偶数",
        "与 k 差为 2 的倍数",
        "与 k 奇偶相同",
    ),
)
MAP = (
    ("照抄", "仍用它本身", "无须变换", "保持数值", "直接沿用", "不做改动", "映射为自身"),
    (
        "自乘一次",
        "改成二次方",
        "用它和它自己的积",
        "平方后再使用",
        "计算 x 乘 x",
        "求平方值",
        "乘上自己",
    ),
    (
        "去掉符号",
        "将负数变正，其余不动",
        "转为绝对值",
        "改用它离 0 有多远",
        "忽略正负号",
        "取非负的大小",
        "求 abs(x)",
    ),
    (
        "扣除 k",
        "变成原数减 k",
        "取它减 k 的差",
        "向下平移 k",
        "替换为 x - k",
        "减掉 k",
        "加上 k 的相反数",
    ),
)
END = (
    (
        "把所得值加总，无项给 0",
        "返回累加的结果，空算 0",
        "求这些数相加的和，没有则是零",
        "输出总计，没选中就给零",
        "返回全部数的和，无则 0",
    ),
    (
        "取最大的结果，若空则取 0",
        "有值就返回最高的数，否则用零",
        "输出其中的最大数，一个都没有就返回零",
        "挑出最高值，没得挑就给 0",
        "返回最大项，空时回传 0",
    ),
    (
        "取最小的结果，若空则取 0",
        "有值就返回最低的数，否则用零",
        "输出其中的最小数，一个都没有就返回零",
        "挑出最低值，没得挑就给 0",
        "返回最小项，空时回传 0",
    ),
    (
        "把结果按先后排成列表返回",
        "输出不改顺序的数组",
        "按原来的次序把每个结果都放到返回列表里",
        "用列表返回，保留顺序和重复项",
        "给出按处理顺序的结果序列",
    ),
    (
        "统计最终有几种值",
        "返回处理后的数共有多少种",
        "重复的算一种，输出种类数",
        "返回结果集合的大小",
        "相同只算一次，求结果数量",
    ),
)
FRAMES = (
    "输入是 xs 和整数 k。{a}。留下{b}的那些数，各自{c}。做完后{d}。",
    "请{a}。凡是{b}的值都{c}，别的值不用。最后{d}。k 为整数。",
    "依下列步骤操作，k 是整数。①{a}；②筛出{b}的；③对筛出的每个数{c}；④{d}。",
    "最终需要{d}。为此，先{a}，再仅选{b}的数据，对入选的每个数{c}。参数 k 是整数。",
    "k 是整数。数据来自以下操作：{a}。条件是{b}，没满足的不参与。合格的逐一{c}，接下来{d}。",
    "具体需求如下。{a}。其中{b}的才合格，每个合格项{c}，由此{d}。k 总是整数。",
)
OPEN = (
    "实现 solve(xs,k)。",
    "写函数 solve(xs, k)。",
    "solve(xs,k) 的要求如下。",
    "请你完成 solve(xs,k)。",
    "写出 solve(xs,k) 的 Python 代码。",
)


def examples(seed, copies):
    if not 1 <= copies <= 64:
        raise ValueError("copies out of range")
    rng = Random(seed)
    for plan in plans(False):
        code = teaching_program(plan)
        emitted = set()
        choices = [
            (*alts[i], *course[i][:2])
            for i, alts, course in zip(
                plan, (READ, KEEP, MAP, END), (STREAMS, FILTERS, PROJECTIONS, REDUCTIONS), strict=True
            )
        ]
        for _ in range(copies):
            a, b, c, d = (rng.choice(x) for x in choices)
            text = rng.choice(OPEN) + rng.choice(FRAMES).format(a=a, b=b, c=c, d=d)
            if text not in emitted:
                yield text, code, "rephrase"
                emitted.add(text)


def training(seed, copies):
    previous, old = original(False)
    extra = list(examples(seed, copies))
    allowed = {code for _, code, kind in previous if kind == "reason_course"}
    if {code for _, code, _ in extra} != allowed:
        raise ValueError("new program in rewrite course")
    merged = previous + extra
    return merged, dict(
        pilot=False,
        parent=old,
        rows=len(merged),
        rewrites=len(extra),
        copies=copies,
        seed=seed,
        added=hashed(extra),
        training=hashed(merged),
    )
