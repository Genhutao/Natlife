"""Independent descriptions. Imported by the evaluation harness, never by training."""

QUESTIONS = (
    (
        "给n个整数a和整数k，0≤k≤n≤80。写solve(a,k)。从a中按原顺序选恰好k个数，"
        "从第1个开始依次加、减、加、减。返回能达到的最高分。k为0时分数为0。时间O(n*k+n)。"
    ),
    (
        "实现solve(a)。a是长度不超过2000的整数列表。统计满足下列条件的连续段数目。"
        "一段至少两个元素，首尾两项数值相同，整段相加严格大于零。按位置区分。时间不超过O(n²)。"
    ),
    (
        "参数依次为非空矩形整数表g和非负整数k。写solve(g,k)。从左上到右下，只准向右或向下。"
        "支付沿途每格的数，包括首尾，每次改变移动方向还要付k。首步没有转向费。"
        "返回最小总费用。表最多100行100列，要求时间与格子总数成正比。"
    ),
    (
        "小写英文字母串s和t的长度都不超过60。实现solve(s,t)。从s保序挑字符拼成t，"
        "任何两个所挑字符在原串中都不能相邻。问有几种挑法，下标不同就分开计数。"
        "空串只算一种挑法，结果不取模。时间O((len(s)+1)*(len(t)+1))。"
    ),
    (
        "请写solve(a)。a是一列整数。选择若干互不重叠的相邻元素对，两对之间还要至少空出一项。"
        "每对贡献两数之差的绝对值。求能获得的最大贡献总和，允许一对也不选。时间O(len(a))。"
    ),
    (
        "实现solve(n,edges)。顶点编号0至n-1，n为正。边表中每条记录[u,v,w]表示从u到v，"
        "u<v，费用w为正整数。要从0走到n-1，沿途相邻两条边的费用必须一奇一偶。"
        "求最小总费用，走不到则返回-1。时间O(n+len(edges))。"
    ),
)


def rephrase(spec):
    metric = (
        "记录出现过多少种整数",
        "记录各数从第二次起一共出现了多少次",
        "记录有多少种整数在这一段里出现不止一次",
        "把每项的绝对值相加",
        "清点数值为零的项",
        "清点奇数项",
    )[spec.metric]
    comparison = "大于或等于" if spec.lower else "小于或等于"
    bound = ("limit", "limit 加一", "一", "二")[spec.bound]
    direction = "最短" if spec.lower else "最长"
    question = (
        f"{direction}的合法段包含几项",
        "一共有几段合法",
        "所有合法段包含的项数累加是多少",
        f"并列{direction}的合法段共有几段",
    )[spec.output]
    args = "values,limit" if spec.bound < 2 else "values"
    extra = "，另有正整数limit" if spec.bound < 2 else ""
    return (
        f"请回答，{question}？函数名为solve({args})。values是整数列表{extra}。"
        f"选连续且至少一项的一段，{metric}。计算结果{comparison}{bound}就算合法。"
        "不同的起点或终点要分别考虑。没有合法段时答案是0。要求线性时间。"
    )
