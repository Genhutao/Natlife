"""Second synthetic curriculum for scope of retractions and result changes.

Speaker substitutions preserve the same event and consequence. Signed descriptions
cover change of state, consequences of a delay, recovery and degree modifiers.
Nothing from evaluation is imported. Reuse the original CPU training objective.
"""

import argparse

from .outcome_course import Example, build, pick
from .outcome_observed import JOIN, OPENING, PAIRS, WHEN, activities, consequence, question, spoken
from .outcome_train import train
from .studio import SPEAKERS


def speaker(r):
    branch = r.randrange(4)
    if branch == 0:
        return r.choice(SPEAKERS)
    if branch == 1:
        letter = r.choice("爷奶叔舅姨妈妈爸爸哥哥姐姐弟弟妹妹伯婶嫂")
        kin = letter + letter
    elif branch == 2:
        kin = pick(
            r,
            "姑妈|姨妈|小姑|舅妈|姑父|外婆|表亲|姐夫|外公|小姨|婶子|姑母|舅父|小叔|大伯|姨父|表姐|表弟|堂妹|堂兄|堂哥",
        )
    else:
        kin = pick(
            r,
            "搭档|徒弟|同屋|邻居|家人|同伴|同事|队友|客户|伙伴|朋友|亲戚|表亲|师弟|室友|小伙伴|老师|好友|同桌|同学",
        )
    return pick(r, "我|我|我|我的|我家|俺家|") + kin


def lead(r):
    if r.random() < 0.36:
        return pick(r, OPENING)
    style = pick(r, "老实|实在|真心|坦白|认真|直白|真|实诚|公道|实话|实在的|心底")
    return pick(
        r,
        f"讲句{style}话，|说句{style}话，|说点{style}的，|说句{style}的，|说说我的感受，|"
        "说一句啊，|我来说两句，|讲真，|实话讲，|说来话长，|想起上回，|真要说的话，|"
        "这么一说我想起来了，|说件小事，|听我说，|说来有意思，|言归正传，|你听我讲，",
    )


def change(r, j, sign):
    """Sample result semantics independently from method and reporting frame."""
    degree = pick(r, "了点|了很多|了许多|了不少|了一大截|了一点|多了|了些|了一些|了好多|不少")
    if r.random() < 0.22:
        return consequence(r, j, sign)
    if r.random() < 0.3:
        adj = pick(r, PAIRS[j][sign])
        return (
            pick(r, "感觉|做完|我也|我感觉|结果|还真|明显|确实|相比之下|比原来|好像||")
            + adj
            + degree
        )
    if j == 0:
        obj = pick(r, "故障|烦恼|障碍|困难|麻烦事|毛病|小问题|难点|难题|困扰|问题")
        v = pick(r, "解决|消除|处理|排除|搞定|化解")
        focus = pick(r, "我遇到的|这次的|原来的|那个|不少|我的|一个|新发现的|")
        if sign:
            return pick(
                r,
                f"{obj}根本没变|{obj}还是没消失|{obj}还是跟原来一样|{obj}还是那样|{obj}和以前一样|"
                f"{obj}依然存在|还是没能{v}{focus}{obj}|{obj}一点也没解决|{obj}仍然没有改善|"
                "完全没有好转|还是原来那样|还是老问题|真不怎么好用|没见到效果|结果毫无起色",
            )
        return pick(
            r,
            f"{v}了{focus}{obj}|替我{v}了{obj}|终于{v}掉了{obj}|{obj}最终解决了|"
            f"把{focus}{obj}都{v}了|这回倒是{v}了{obj}|所有{obj}都排除了|"
            "效果意外地好|确实帮上忙了|真的奏效了|这法子管事|这下见效了|事情做成了",
        )
    if j == 1:
        unit = pick(r, "时间|工夫|时长|等待时间")
        if sign:
            return pick(
                r,
                f"实在太浪费{unit}了|真耽误{unit}啊|比想象中还慢|耽误了我很多{unit}|"
                f"花了大把{unit}|{unit}浪费掉不少|我差点就晚了|拖到最后一刻|真是磨蹭|效率变低了",
            )
        return pick(
            r,
            f"可省{unit}了|比以前快多了|短短一会儿就结束|比原来少花不少{unit}|"
            f"眨眼就办妥了|没多大{unit}就做完了|没几分钟就完了|进展很迅速|效率上去了|刚开始就搞定了",
        )
    if j == 2:
        if sign:
            recovery = pick(
                r, "歇一阵子|休息半天|坐好一会儿|缓很久|喘好久|歇半天|躺很久|躺半天|歇很久|休息很久"
            )
            body = pick(r, "腿|双手|两条胳膊|两只手|双腿|手臂|手|腿脚|胳膊肘")
            end = pick(r, "能站起来|有力气|能缓过劲来|恢复体力|能继续|走得动|缓过劲|有精神")
            return pick(
                r,
                f"我得{recovery}才{end}|得{recovery}才{end}|{recovery}才{end}|"
                f"累得连{body}都不想动|干完{body}都抬不动|累得{body}都没力了|累到{body}发软|"
                f"我累到{body}都动不了|简直累散架|我觉得相当吃力|一点劲儿也没剩",
            )
        return pick(
            r,
            "力气还有的是|没有太大消耗|不需要使劲|居然没消耗太多体力|省下好些力气|不需要休息|"
            "压根不觉得辛苦|真是非常轻松|没把我累坏|我都没有累到|几乎不出力",
        )
    who = pick(r, "心情|心里|我也|人都|做完|我一下子|我整个人|我现在|现在我|一下子|整个人都|我")
    mood = pick(r, PAIRS[3][sign])
    return (
        who
        + mood
        + pick(r, "起来了|起来啦|了不少|了很多|了好多|了起来|极了|了许多|了些|多了|了一点")
    )


def narrated(r):
    if r.random() < 0.40:
        return spoken(r)
    c, a, b = activities(r)
    j, sign = r.randrange(4), r.randrange(2)
    if r.random() < 0.14:
        return question(r, c, a, b, j)
    val = change(r, j, sign)
    opening = lead(r) if r.random() < 0.42 else ""
    t = pick(r, WHEN)
    verb = pick(
        r, "用|选过|试了|改用了|用了|选的是|尝试了|选了|最后选了|换成|又用|换成了|特地试了|还是用了"
    )
    when = pick(r, "时|的时候|那回|的时候，|，|时，||||")
    layout = pick(
        r,
        "{P}{D}{I}{C}{T}{V}{A}|{P}{I}{D}{C}{T}{V}{A}|{P}{C}{T}{I}{V}{A}|"
        "{P}{I}{C}{V}{A}|{P}{I}{C}的时候{A}|{P}{I}{D}用{A}来{C}|"
        "{P}{D}{I}用了{A}来{C}|{P}{D}{I}{V}{A}去{C}|{P}{I}{C}时{V}{A}|"
        "{P}{D}{I}试了一下，{C}{V}{A}|{P}{D}{C}{I}{V}{A}",
    )
    template = layout + "{J}{L}{Y}。"
    fields = {
        "P": opening,
        "D": t,
        "C": c,
        "A": a,
        "T": when,
        "I": "我",
        "V": verb,
        "J": pick(r, JOIN),
        "L": pick(r, "用完|实测|最后|我发现|真是|结果|反正|之后|后来|做完了|这次|这回|一下子|||||"),
        "Y": val,
    }
    chance = r.random()
    if chance < 0.65:
        return build(template, "observe", j, ("good", "bad")[sign], **fields)
    who = speaker(r)
    line = template.format(**fields)
    if chance < 0.81:
        fields["I"] = who
        return Example(template.format(**fields))
    if chance < 0.93:
        correction = pick(
            r,
            "抱歉，|纠正下，|刚才说错了，|说反了，|记岔了，|我说错啦，|弄错了，|更正一下，|讲错啦，|搞混了，|",
        )
        source = pick(
            r,
            f"这是{who}的经历|说的是{who}|这事是{who}做的|这其实是{who}说的|这是{who}的情况|"
            f"其实做这件事的是{who}|{who}才试过|试的人是{who}|其实是{who}试的|那是{who}的感受|"
            "这事我没做过|我本人没试|那是转述|请不要记录|这句话撤回|前面那句是举例的|以上都不是真的",
        )
        return Example(line + correction + source + "。")
    return Example(
        pick(
            r,
            f"{who}的说法是，{line}|这句是{who}发的：{line}|{who}以为{line}|假定{line}|"
            f"别误以为{line}|千万别记住，{line}|前面那句没说过：{line}|我可没说{line}|"
            f"我{c}没试过{a}，{who}说{val}。|我问{who}，{c}选{a}是不是{val}？",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_observed_scope")
    p.add_argument("--steps", type=int, default=3650)
    p.add_argument("--seed", type=int, default=948081)
    p.add_argument("--rate", type=float, default=0.00057)
    args = p.parse_args()
    train(
        args.name,
        args.steps,
        args.seed,
        32,
        args.rate,
        base="n1_outcome_observed",
        course=narrated,
        extra=(
            "outcome_refine.py",
            "outcome_spans.py",
            "outcome_indirect.py",
            "outcome_observed.py",
            "outcome_observed_scope.py",
        ),
    )
