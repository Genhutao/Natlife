"""Consequence paraphrases with indirect goals. For training an outcome head only."""

import argparse

from .outcome_course import Example, build, pick
from .outcome_refine import PRIORITY, effect
from .outcome_spans import diversify, noun
from .outcome_train import train
from .studio import SPEAKERS

ADVANTAGE = (
    (
        "帮上了大忙|总算解决了|真挺有用|效果真不错|真有帮助|居然办成了|搞定问题了|问题解决了|有点起色|实测有用|特别管事|终于做到了|效果比想的好|总算搞定了|倒也有用|终于弄好了|真能解决问题|有些用|还怪好用的",
        "依旧没解决|没帮上什么忙|搞了半天还不行|依然没效果|用处不大|没派上用场|真没啥用|跟没做一样|解决不了问题|照样失败了|问题还在|整个白费|没什么帮助|一点儿没用|一点用处没有|实际没作用|没成功啊|问题照旧|根本没帮上忙",
    ),
    (
        "省下大把时间|不用等|很快完事儿|没多会儿就好了|没多久就办完了|效率真高|不到一会儿就完了|花的时间少多了|耗时更短|时间省了很多|节省了一半时间|转眼就结束了|速度比原先快|比原来用的时间短多了|做起来很快|比平常快|进展飞快|三两下就搞定了|立马就做完了",
        "等得花都谢了|比平常费时|用时比之前长|几乎迟到了|害我迟到|花的时间多多了|速度很慢|耽搁了不少时间|效率好低|用时很久|特别耽误事|拖了很多时间|效率太低|时间全搭进去了|迟到了|磨蹭了好半天|速度慢了不少|耽搁好久|工夫全白费了|这么做慢了许多",
    ),
    (
        "省了好些劲|没感到累|居然还有力气|没累着|竟然很轻松|做完跟没做似的不累|我几乎没使劲|没用掉多少体力|完全不费力|不辛苦|比平常轻松|一点力气都没花|不怎么消耗体力|完全没把我累坏|我都不觉得累了|好省劲|体力省了好多|不用花多少力气",
        "干完腿都软了|累得走不动|累得抬不动腿|累得快要趴下了|我得休息半天|我连胳膊都抬不动了|弄完一点力气都没了|累得我动不了|比平时还累|歇了好久才缓过劲来|比上次吃力多了|太辛苦|费了好些力气|累得要歇一会|我差点没累趴|做完就想躺着",
    ),
    (
        "心情一下子好起来了|整个人都放松了|比原先高兴多了|挺治愈的|很舒坦|开心起来了|没那么焦虑了|舒服了许多|没那么紧张了|心里轻松多了|感觉挺美的|我不再烦躁|变得很安心|心里很舒畅|人也愉快起来了|做完感觉很幸福|我心里特别舒坦",
        "我烦得要发疯|越来越难过|整个人很丧|真的很郁闷|我开心不起来|心里堵得慌|越发烦躁了|整个人很低落|让人不开心|感觉好压抑|伤心死了|越做越郁闷|越想越难受|我都要抓狂了|我心里很烦|心里闷闷的|感觉更不安了",
    ),
)
REQUEST = (
    "只论结果|按我实际尝试的效果|我想要有用的|根据过往的成效|看哪个管用|只管哪种更有效|看哪种能解决问题|只看最终效果|主要看成效|按实际效果选|我关心效果|比较实际用处",
    "我得马上走|我马上得去开会|我得早点回去|我快迟到了|我着急回家|今天得赶场|快到点了|留给我的时间不多|我等会儿有约|我待会要开会|我一会儿还有事|我有急事|我后面还有安排|我很快就要出门",
    "我不想太辛苦|不想多费劲|我刚下班特别疲惫|我想保留点体力|不打算浪费太多力气|我不想折腾太累|我希望省点力|我很疲倦|今天已经很累了|我不想花太多力气|我想少费些体力|没力气了|希望别耗费力气",
    "我有点闷闷不乐|我情绪有点低落|我想散散心|今天心里很烦|我需要放松|我现在心情不大好|我挺压抑的|我想调整下心情|想尽量开心点|我想缓解压力|我需要舒缓情绪|我想放松一会|心情有点低落|我有点烦躁|我想让自己心情好一些",
)


def blended(rng):
    r = rng
    if r.random() < 0.56:
        return diversify(r)
    c, a, b = noun(r), noun(r), noun(r)
    j = r.randrange(4)
    f = r.randrange(2)
    owner = r.choice(SPEAKERS)
    p = pick(
        r,
        "这次|我上回|之前|最近|昨天|今天|我刚才|回想起来，|这两天|前天晚上|刚刚|上次|想起来了，|这回|刚才|我刚|",
    )
    suffix = pick(r, "啊|呢|多了|太多了|了|得够呛|的很|多啦|得很|了呀|得要命|得离谱|了一些||||")
    result = pick(r, ADVANTAGE[j][f]) if r.random() < 0.66 else effect(r, j, f)
    val = (
        pick(r, "我发现|我感觉|比起来|效果是|竟然|弄完|真是|结果|说实话|发现|这下|这回|简直|实际||||")
        + result
        + suffix
    )
    ask = pick(r, REQUEST[j] + "|" + PRIORITY[j])
    if j == 1 and r.random() < 0.42:
        amount = pick(r, "三|四|二十|十几|五|15|8|22|半个|几")
        ask = pick(
            r,
            f"只剩{amount}分钟|我{amount}分钟后就得出门|我还剩{amount}分钟|再过{amount}分钟要开会|我只有{amount}分钟|我{amount}分钟以后得走|我{amount}分钟后还有安排",
        )
    if r.random() < 0.2:
        return Example(
            pick(
                r,
                f"{owner}曾经{c}时选过{a}，{val}|我同事告诉我他用{a}来{c}，{val}|听别人说我{c}选{a}就能{val}|我还没试过{a}来{c}，人家说{val}|转述{owner}的话，我{c}选{a}，{val}|我只是希望{c}选{a}后{val}|我没试，怎么知道{c}时选{a}会{val}呢|{owner}还得{c}，{ask}，你能给他建议吗|我不确定{c}时{a}会不会{val}|我准备试试{a}，希望{val}|我从没试过{a}来{c}的办法|我下回想{c}，有什么注意事项",
            )
        )
    if r.random() < 0.65:
        h = pick(r, "时|的时候|那次|时候|的时候，||")
        v = pick(
            r,
            "选了|用|试的是|改用|试了|选的是|用过|还是|选择|选|又选了|还是用了|试着|试过|用的是|特意试了",
        )
        join = pick(r, "来|去|帮我|做|来帮我")
        lead = pick(r, "我这次|我又|我刚|这回我|今天我|前天我|我上回|我")
        t = (
            pick(
                r,
                "{P}我{C}{H}{V}{A}|{P}{C}我{V}{A}|{P}我试了{A}{J}{C}|{I}用{A}{J}{C}了|{I}试了{A}{J}{C}|{I}{C}{H}{V}{A}|{P}，我{C}{H}{V}{A}|{P}，我{C}时{V}{A}|{I}{C}是用{A}|提到{C}，我昨天{V}{A}|我{P}用{A}{J}{C}|我昨天{C}，{V}{A}",
            )
            + pick(r, "，|。|，|，|；| ")
            + "{Y}。"
        )
        return build(t, "observe", j, ("good", "bad")[f], P=p, C=c, A=a, H=h, V=v, J=join, Y=val, I=lead)
    i = pick(
        r,
        "再|下回|我下回|如果下次|我还要|今天还要|我又得|今天得|我还得|再去|我得|我准备|今天去|我打算|我要|想|下次|",
    )
    h = pick(r, "时|的话|的时候|那天|时的话|的时候|这件事|了||")
    q = pick(
        r,
        "给点建议|你会推荐哪一种|你会怎么选|你觉得用什么好|你有什么好建议|你会怎么建议我|帮我想个法子|按以往经验给个建议|你会怎么建议|按经验推荐一个|怎么安排合适|你有什么好办法|你觉得怎么做合适|你推荐哪个|你会优先选哪个|我更适合哪个",
    )
    if r.random() < 0.56:
        question = pick(
            r,
            "{A}还是{B}|{A}还是{B}，{Q}|在{A}和{B}中，{Q}|{A}跟{B}，{Q}|{A}、{B}，{Q}|{A}和{B}之间{Q}|选{A}还是{B}",
        )
        action = "compare"
    else:
        question = "{Q}"
        action = "recommend"
    t = pick(
        r, "{I}{C}{H}，{W}。#|{I}{C}{H}。{W}，#|{I}{C}，{W}，#|{W}，{I}{C}{H}，#|{I}{C}，#？{W}"
    ).replace("#", question)
    return build(t + "？", action, j, "none", I=i, H=h, A=a, B=b, C=c, W=ask, Q=q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_indirect")
    p.add_argument("--steps", type=int, default=4100)
    a = p.parse_args()
    train(
        a.name,
        a.steps,
        934781,
        32,
        0.00089,
        base="n1_outcome_spans",
        course=blended,
        extra=("outcome_refine.py", "outcome_spans.py", "outcome_indirect.py"),
    )
    from .outcome_dev import run

    run(a.name)
    from .outcome_audit import run as history

    history([a.name])
