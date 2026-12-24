"""Learn omitted operands in comparisons. Contrast quantities, negation and descriptions."""

from .expression_ellipsis_fit import VERSION as PARENT
from .expression_ellipsis_fit import sample as replay
from .expression_fit import run
from .quantity_digits import spell

VERSION = "n1_expression_comparison"


def shorter(r):
    def p(s):
        return r.choice(s.split("|"))

    v = r.randint(1, r.choice([9, 9, 9, 39, 99, 249, 999, 9999]))
    n = str(v) if r.random() < 0.52 else spell(v)
    before = p(
        "|||||那么|现在|你试试|那就|我想问|在这基础上|接着|那个值|让它|用刚才的数|让这个数字|把这个答案|让上面的数|结果|比上一个答案|那个答案|那|得数|接下去|这次|比之前|从上面接着|那个结果|继续|在原来的基础上|继续往下|按这个数|上面的结果"
    )
    after = p(
        "|||||呀|呢|是多少|会变成几|是多少啊|会变成多少|等于多少|会得到什么|试试|是几|得到的数是多少|呢喵|呗|好不好|呢那"
    ) + p("||||？|。|?|！")
    prefix = before + p("|||就|又|再|再|又要|还要|往下|继续|再给我|如果")
    kind = p("minus|plus")
    signal = p(
        "少|少|少|少了|少上|少个|少掉|小|小了|小个|减少|减少了|减小|减小了|减去|扣掉|扣去|扣|降低|降低了|降|减|减掉|变小|下降|下降了|去掉"
        if kind == "minus"
        else "多|多|多|多出|多了|大|大了|增加|增加了|增大|加大|加|加上|添上|加进|提高|提高了|增|上升|上升了|多加|增添|往上加|外加"
    )
    gap = p("||||||| |  ")
    label = "carry"
    form = "plain"
    if r.random() < 0.45:
        mode = r.randrange(7)
        s = [
            prefix
            + signal
            + gap
            + n
            + p(
                "个|次|天|件事|条消息|分钟|小时|件|天假期|块钱|封信|条鱼|本书|杯茶|公斤|块|人|页|个数字|个字|道题|道算术题|元|只|条|个西瓜|点|条线索|米|年|份|碗|瓶|种可能|个月|位同事|个人"
            ),
            prefix
            + p(
                "不少于|至少|大于|至多|不超过|小于|不低于|还有|仅有|超过|能有|为什么是|一共|最多|等于|不够|好像是|给我|写出"
            )
            + n,
            prefix
            + p(
                "是多少|到底多少|要多大|是多大|小多少|会少多少|有没有少|多不多|少不少|最小多少|多少钱|有多大|哪儿错了|为什么会多|多大了|现在几点|要多少个"
            ),
            prefix
            + p("不能|不要|请勿|别|先别|不用|不需要|没有|不想|又不是让你|我没说|并没有|并不想")
            + signal
            + n,
            p(
                "我|同事|有人|仓库里|昨天|那个房间里|那一天|后来|实际|他|那个人|她|我们组|我记得|他最近|这边|本来就|旁边|楼下|包里|一共|去年|今天|甲方"
            )
            + p("还|好像|又|才|就|又要|突然|还真|好像又|明明")
            + signal
            + n,
            p("第|不大于|有|我选|请选|给你|我买了|房间|我觉得|我发了|我需要")
            + n
            + p("号楼|天|次|号房|个|条|题|页|份|遍|个月|倍|年|名|个问题|把伞|点了")
            + p("有点少|太多|不嫌多|也太少了|谁多谁少|才够|好多|挺大|多一点"),
            p("你|我|那你觉得|他|你知道|你希望|如果|谁|我能|这道题|当时")
            + p(
                "非算不可|必须算|一定要给答案|肯不肯做|不想给结果|想不想做题|想多了|可以拒绝|一定要算|拒绝我|最后再算|想自己作主|说了算|别勉强|要不要做这道题|有没有权利拒绝|不算也行|不用算|决定怎么答|改天再说|喜欢怎么回答"
            ),
        ][mode] + after
        return s, "other", "plain", ("out",) * len(s)
    if r.random() < 0.17:
        prefix = (
            p("只给结果|直接写数字|只输出数字|只回答数字|只给答案|只说结果|只要数字")
            + p("，|：|。| ")
            + prefix
        )
        form = "digits"
    line = prefix + signal + gap + n + after
    targets = (
        ("out",) * len(prefix)
        + (kind,)
        + ("continue",) * (len(signal) - 1)
        + ("out",) * len(gap)
        + ("number",) * len(n)
        + ("out",) * len(after)
    )
    return line, label, form, targets


def draw(r):
    return shorter(r) if r.random() < 0.29 else replay(r)


if __name__ == "__main__":
    run(
        VERSION,
        seed=375894,
        steps=1720,
        draw_sample=draw,
        parent=PARENT,
        count=79500,
        rate=0.00051,
        source=("expression_ellipsis_fit", "expression_comparison_fit"),
    )
