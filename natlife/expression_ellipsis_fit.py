"""Distinguish ellipsis after a result from a command about an object."""

from .expression_fit import run
from .expression_scope_fit import VERSION as BASE
from .expression_scope_fit import context
from .quantity_digits import spell

VERSION = "n1_expression_ellipsis"


def short(r):
    def p(s):
        return r.choice(s.split("|"))

    def num():
        n = r.randint(0, r.choice([9, 9, 9, 99, 999, 9999]))
        return str(n) if r.random() < 0.5 else spell(n)

    left = p(
        "|||||好，|那|然后|接下来|接着|那就|刚才的数|拿上次的结果|再给我|现在|好嘞，|请|上一个结果|原来的数|把它|上面那个|在这个基础上|那再|继续|下一步|然后就|那我们|得数|这个答案|接上步|按前面的结果|这个数|前面的值|那么|最后"
    )
    end = p(
        "||||||吧|呢|呀|是多少|的结果|等于几|等于多少|喵|呢喵|得到多少|试试|试试看|等于啥|看看|得数呢"
    ) + p("|||||？|?|！|。")
    kind = r.choice(["plus", "minus", "times", "split"])
    signal = p(
        {
            "plus": "+|＋|加|加上|加上去|多加|再加|再加上|加个|外加",
            "minus": "-|−|减|减去|扣除|减掉|再减去|再减|去掉",
            "times": "×|*|乘|乘以|乘上|再乘|再乘上|再乘以",
            "split": "÷|/|除以|再除以",
        }[kind]
    )
    a, b = num(), num()

    def out(s, k="out"):
        return [k] * len(s)

    if r.random() < 0.35:
        s = (
            left
            + p("||再|就|又|给我")
            + p(
                "加|多加|加点|多放|加上|添|再给|给|补|乘坐|减掉|再来|我还想加|帮我加|除掉|减少|添加|加上我就有|要|加我|一起加了"
            )
            + p("||点|一点|一些|" + a + "|半")
            + p(
                "个苹果|块糖|碗面|个人|只猫|点盐|撮盐|少许糖|句话|人|元|斤|只|本|件|滴|个|天|条鱼|条消息|颗星星|件衣服|页|米|句话|道题|块钱|杯水|度|把劲|位朋友|碗饭|条记录|件行李|好友|次|首歌|个同学|人进群|进来|个好友|罐头|面条|一点儿水"
            )
            + end
        )
        return s, "other", "plain", tuple(out(s))
    if r.random() < 0.32:
        start = left + a
        prefix = out(left) + out(a, "number")
        act = "compute"
    else:
        start = left
        prefix = out(start)
        act = "carry"
    gap = p("|||||| |  ")
    s = start + signal + gap + b + end
    tags = prefix + [kind] + out(signal[1:], "continue") + out(gap) + out(b, "number") + out(end)
    if r.random() < 0.12:
        extra = p(
            "只回答结果|只给数字|只说结果|只要数字|直接说答案|只写答案|回答数字即可|只说答案|答案给数字|只写得数"
        ) + p("：|。|，| ")
        return extra + s, act, "digits", tuple(out(extra) + tags)
    return s, act, "plain", tuple(tags)


def sample(r):
    return short(r) if r.random() < 0.36 else context(r)


if __name__ == "__main__":
    run(
        VERSION,
        seed=913601,
        steps=1290,
        draw_sample=sample,
        parent=BASE,
        count=55000,
        rate=0.0006,
        source=("expression_scope_fit", "expression_ellipsis_fit"),
    )
