"""Learn ownership, outcome polarity and boundaries from synthetic first-person trials.

All generation happens offline. No examples or lexical features accompany the
saved weights into Reader.forward. The standard frozen N1 vocabulary, heads,
objective, decoding and runtime write thresholds are unchanged.
"""

import argparse

from .outcome_course import Example, build, labels, pick
from .outcome_indirect import ADVANTAGE, REQUEST, blended
from .outcome_language import ASPECTS
from .outcome_refine import PRIORITY, effect
from .outcome_spans import noun
from .outcome_train import train
from .studio import SPEAKERS

# Separate discourse (including forms of 说) from someone's reporting a quote.
OPENING = (
    "想起一桩事，|回想一下，|对了，|我跟你说，|现在想来，|话说回来，|"
    "说来也巧，|说真的，|说实话，|老实说，|简单说，|跟你说个事，|"
    "说来挺怪，|想起来一件事，|讲起来，|要说这件事，|话说，|记起来了，|"
    "顺便说说，|忘了跟你讲，|回头想想，|我补充一句，|还记得，|实话实说，"
)
WHEN = "这阵子|前些天|大前天|早晨|今天早上|昨天|上周|最近|上次|刚刚|今天|那天|后来|刚才|||"
JOIN = "，|；|。|，|，|，|，|。"
PRED = (
    "试了一遍|选的是|试用过|用了|用过|又选了|换成了|改用|最后选了|选了|"
    "尝试了|试了|选择了|采用了|用|挑了|选择的是|试过|试的是|用的是|就用|试用的是"
)
# Short phrases allow grammatical negation to affect the outcome only.
PAIRS = (
    ("有成效|见效|有用|好用|起作用|管用|有效|适合我", "糟糕|差劲|糟|失败"),
    ("省时|快|省时间|高效|节约时间", "耗时|慢|费时|费时间|耗时间|耽误时间"),
    ("轻松|省力气|省力|省劲", "辛苦|费劲|吃力|费力气|累|耗体力|费力"),
    ("开心|快乐|高兴|放松|舒心|愉快|舒坦|舒服", "紧张|焦虑|烦闷|难受|郁闷|抓狂|伤心|沮丧"),
)
CONSEQUENCES = (
    (
        "困扰消失了|把那个麻烦处理掉了|最大的难题被解决了|可算见效了|真帮到了我|"
        "把困扰我的事解决了|把这事办妥了|这办法能行|确实有点效果|帮我解决了难题",
        "毛病还在|老毛病照旧|局面还是没变|没能解决我的问题|麻烦完全没消除|"
        "做了也白做|结果还是失败|根本行不通|做完和原来一样|难题还是没解决",
    ),
    (
        "眨眼就做完了|用不了多久就结束了|时间空出来好多|比预计的快|没等多久就办好了|"
        "效率提升了|办完还早|时间还早得很|才一小会儿就结束了",
        "速度变慢了|等到天都黑了|耽误我办事|真是低效|等了老半天才好|多耗了半天|"
        "效率真低|花的工夫可多了|赶不上了|拖到最后才弄好",
    ),
    (
        "连汗都没出|终于能省点劲了|做完还有劲|不用使多少劲儿|一点体力也没消耗|"
        "没费多大劲|我都不用歇|腿脚一点都不累|我还挺有精神",
        "干完只想躺下|得坐下喘口气|胳膊酸得动不了|休息了半天才有劲|腿累得发抖|"
        "喘了半天才缓过来|我不得不停下歇歇|得歇一阵才有力气|人都要累倒了",
    ),
    (
        "人也舒展了|我笑得合不拢嘴|总算放松了|内心挺安定的|心里很自在|"
        "越做越开心|我不再那么烦了|说不出的舒心|愁绪都散了",
        "越干越郁闷|烦到想哭|心都凉了|真叫我抓狂|完全开心不了|"
        "越想就越生气|我很不愉快|干完心里很堵|心情坏透了",
    ),
)


def consequence(r, j, sign):
    """Generate both signs with similar subjects, adverbs and degree markers."""
    chance = r.random()
    if chance < 0.36:
        return effect(r, j, sign) if chance < 0.18 else pick(r, ADVANTAGE[j][sign])
    if chance < 0.56:
        return pick(r, CONSEQUENCES[j][sign])
    if chance < 0.76:
        if j == 0:
            target = pick(r, "结果|效果|实际效果|成效")
        elif j == 1:
            target = pick(r, "效率|速度|办事效率")
        elif j == 2:
            target = pick(r, "剩下的体力|余力|剩下的力气")
        else:
            target = pick(r, "心情|我的情绪|我的心情|情绪")
        change = pick(r, "变得|比原来|反而|一下子|比之前|变|明显|越发|比上次|还是|")
        degree = pick(r, "更|更|特别|很|挺|有些|")
        result = (
            ("好|理想|出色", "差|坏|糟|糟糕|差劲"),
            ("高|好", "差|低"),
            ("多|充足", "少|不足"),
            ("好|愉快|舒畅", "差|糟|坏|低落"),
        )[j][sign]
        if change in ("比原来", "比之前", "比上次"):
            degree = "更"
        return target + change + degree + pick(r, result) + pick(r, "了|了||")
    # An explicit negative verb scopes over a property, not the whole report.
    negate = r.random() < 0.4
    word = pick(r, PAIRS[j][sign ^ int(negate)])
    if j == 0 and negate and not sign:
        return pick(r, CONSEQUENCES[j][sign])
    modifier = (
        pick(r, "根本不|一点儿也不|不太|并不|不怎么|并没有那么|毫不|完全不|一点都不|不")
        if negate
        else pick(r, "相当|格外|特别|太|好|十分|非常|挺|真|尤其|很|蛮|有点|")
    )
    frame = pick(r, "让我|让人|弄得我|使得我|我感觉|真叫我|使我|||") if j == 3 else ""
    ending = "" if negate else pick(r, "极了|得很|多了|得不行|得很呢|||||||")
    if ending:
        modifier = ""
    return frame + modifier + word + ending


def activities(r):
    """Mix plausible activities and arbitrary spans including leading prepositions."""
    c, a, b = labels(r)
    if r.random() < 0.52:
        c = noun(r)
    if r.random() < 0.23:
        c = pick(r, "准备|去|做|参加|联系|复习|检查|学习|回|练习|送") + noun(r)[:4]
    choices = []
    for original in (a, b):
        if r.random() < 0.28:
            candidate = original
        elif r.random() < 0.6:
            candidate = noun(r)
        else:
            candidate = (
                pick(
                    r,
                    "在|先|用|从|跟|跟着|拿|照着|分|靠|让|找|对着|盯着|按|参考|请|借助|带着|自己|直接|和",
                )
                + noun(r)[:4]
            )
        while candidate == c or candidate in choices:
            candidate = noun(r)
        choices.append(candidate)
    return c, *choices


def account(r, c, a, j, sign, val):
    intro = pick(r, OPENING) if r.random() < 0.53 else ""
    when = pick(r, WHEN)
    cue = pick(r, "时|时，|的时候|的时候，|那天|那回|，|||")
    verb = pick(r, PRED)
    repeat = pick(r, "又|还是|仍然|后来|这回|那天|重新|特意|亲自|最终|||||")
    predicate = pick(
        r,
        "{D}{I}{C}{T}{V}{A}|{I}{D}{C}{T}{V}{A}|{D}{C}{T}{I}{V}{A}|{C}{T}{I}{D}{V}{A}|"
        "{D}{I}{C}的时候{A}|{I}{D}{C}时{A}|{D}{I}用{A}来{C}|{I}{D}试着用{A}去{C}|"
        "{D}{I}{V}{A}来{C}了|{C}这事，{I}{D}{V}{A}|{I}{D}试过一回，{C}{V}{A}",
    )
    template = "{O}" + predicate + "{J}{L}{Y}{F}"
    fields = dict(
        O=intro,
        C=c,
        A=a,
        D=when,
        I="我",
        V=repeat + verb,
        T=cue,
        J=pick(r, JOIN),
        L=pick(r, "用下来|当时|这次|做完|现在|最后|后来|结果是|实际|果然|还真是|实测|感觉||||||"),
        Y=val,
        F=pick(r, "。|。|。|。|！|"),
    )
    if r.random() < 0.67:
        return build(template, "observe", j, ("good", "bad")[sign], **fields)
    # Corrupt the speaker, factuality or use of the report, never its outcome.
    who = (
        r.choice(SPEAKERS)
        if r.random() < 0.5
        else pick(r, "她|他|我同学|我妈|我朋友|我同事|别人|朋友|舍友|我妹妹|我邻居|同桌|家里人")
    )
    chance = r.random()
    if chance < 0.28:
        fields["I"] = who
    elif chance < 0.48 and "{V}" in predicate:
        fields["V"] = pick(
            r, "没试|没有选|没用|没选|根本没用过|并未选择|从未尝试过|没有试过|选的不是|并没用"
        )
    elif chance < 0.73:
        fields["O"] += pick(
            r,
            f"听{who}讲，|{who}说：|转述一下，|有人说|{who}告诉我，|假设|如果说|听说|比如说|"
            "假如|举个例子，|我没有说过|我没说|我从没说过|别把这当真，|别记录，|试着复述，|有人以为",
        )
    else:
        quote = template.format(**fields)
        return Example(
            pick(
                r,
                f"请抄这段话「{quote}」|这是{who}的原话：{quote}|“{quote}”这句是{who}说的。|"
                f"{quote}——以上是虚构的。|{quote}那是{who}的经历。|{quote}其实我没试过。|"
                f"{quote}刚才那句说错了。|「{quote}」翻译成英文。|{quote}别把这条记下来。",
            )
        )
    return Example(template.format(**fields))


def question(r, c, a, b, j):
    priority = pick(r, REQUEST[j] + "|" + PRIORITY[j])
    ask = pick(r, "替我选吧|给我点意见|你倾向哪种|我怎么挑|你会选什么|帮我挑个办法|该怎么决定")
    role = "compare" if r.random() < 0.62 else "recommend"
    options = pick(r, "{A}跟{B}|{A}与{B}|{A}还是{B}|{A}和{B}|{A}、{B}") if role == "compare" else ""
    prompt = pick(
        r,
        "{I}{C}{T}{J}{P}{J}#|{P}{J}{I}{C}{T}{J}#|{I}{C}{T}{J}#？{P}",
    ).replace("#", (options + "，" if options else "") + "{Q}")
    return build(
        prompt + "？",
        role,
        j,
        "none",
        C=c,
        A=a,
        B=b,
        P=priority,
        Q=ask,
        I=pick(r, "我想|又到|明天要|我明天去|我下回去|待会要|我打算再|我还要去|下一回|我要|"),
        T=pick(r, "了|那会儿|的话|的时候|时||"),
        J=pick(r, JOIN),
    )


def spoken(r):
    if r.random() < 0.40:
        return blended(r)
    c, a, b = activities(r)
    j, sign = r.randrange(4), r.randrange(2)
    if r.random() < 0.17:
        return question(r, c, a, b, j)
    val = consequence(r, j, sign)
    if r.random() < 0.06:
        text = pick(
            r, "照你的方案做过了|我按建议试过了|刚才按你说的做了|照你推荐的试过了|我试过你说的了"
        )
        text += pick(r, JOIN) + val + "。"
        if r.random() < 0.37:
            return Example(pick(r, "朋友说|我没说|假如|我哥说过|请照念|有人告诉我，") + text)
        return Example(text, "feedback", ASPECTS[j], ("good", "bad")[sign])
    return account(r, c, a, j, sign, val)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_observed")
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--seed", type=int, default=946173)
    p.add_argument("--rate", type=float, default=0.00065)
    args = p.parse_args()
    train(
        args.name,
        args.steps,
        args.seed,
        32,
        args.rate,
        base="n1_outcome_indirect",
        course=spoken,
        extra=(
            "outcome_refine.py",
            "outcome_spans.py",
            "outcome_indirect.py",
            "outcome_observed.py",
        ),
    )
