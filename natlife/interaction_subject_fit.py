"""Disentangle endorsement of the act from interest in the actor's own tastes."""

from pathlib import Path
from random import Random

import torch

from .interaction_compare import NOVEL
from .interaction_object_audit import OUTSIDE
from .interaction_object_fit import NAME as PARENT
from .interaction_object_fit import groups
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import NEG, POS, TARGETS, blocked
from .interaction_read_fit import train

NAME = "n1_interaction_subject"


def examples(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "|||||||其实|我看|嗯|嗯，|对啦|哎|小猫，|说实话|你看|真的|哎，|哈|好啦|我觉得|说真的，|知道吗，"
    )
    pron = p(
        "我|我|我|我|我也|我想我|我一般|我喜欢的其实是|我比较|我个人|我还是|我一直|我就|我更|我倒是|我自己|我其实|我真的|我会|我平时|"
    )
    suffix = p("|||||呀|诶|啦|的|哦|嘛|啊|呢|。|！|~")
    k = p("direct|play")
    v = p("like|dislike")
    tone = p(POS + "|中意|希望|偏好|偏好|偏爱|更爱|爱听|希望|喜欢" if v == "like" else NEG)
    feel = pron + tone
    thing = p(
        TARGETS[k]
        + (
            "|正经回答|直接说结论|直接报答案|马上给出结果|正经算题|说出结论|报出结果|马上答题|干脆回答|直截了当地说结论|直接给出答案|直截了当地告诉我结果|直接一点|先报结论|正经一点回答|认认真真地作答|正经回应|开门见山告诉我结果"
            if k == "direct"
            else "|先逗我再答|答得俏皮些|爱开玩笑|偶尔卖个关子|开点玩笑再答题|先逗我一下"
        )
    )
    who = p("你|他|她|你自己|我朋友|你朋友|别人|对方|室友|大家|我同事|那孩子")
    taste = p(
        "喜欢|爱|讨厌|中意|偏好|偏爱|更喜欢|最喜欢|不喜欢|很爱|爱不爱|喜不喜欢|会喜欢|比较喜欢|平时喜欢|希望|很喜欢|不太喜欢"
    )
    q = p(
        "听你|听他说|听到你|看你|你跟我|你当时|你刚才|听你|听你|你自己|你|听到你自己|看到你|听你跟我|你给我|你能|你可以|看你自己"
    )
    act = p(
        "讲|说|提到|提起|问我|解释|告诉我|表示|主动说|聊|刚刚说|提及|重复|分享|说说|坦白|跟我说|透露|说出"
    )
    quote = p("你|您|自己|你自己|他|她|其他人|那个人|小猫|大家")

    def row(s, a="other", t="none", f="none"):
        return pre + s + suffix, (a, t, f)

    yield row(
        p("我喜欢|我不喜欢|我希望|我想|我爱|我想要|我爱听|我不爱|我比较喜欢|我中意|我想听")
        + q
        + act
        + quote
        + taste
        + thing
    )
    yield row(
        feel
        + q
        + act
        + quote
        + taste
        + p(
            "开玩笑|认真一点|这种回答|逗人|答题|认真回答|给别人报结果|被调侃|皮一下|这种说话方式|开玩笑的人|直接说答案|听到答案|听笑话|直接报答案|你回答|故意不说|拿别人开玩笑|开玩笑的语气|调皮的性格|正经答题"
        )
    )
    yield row(
        feel + p("听|听到|看到|看|知道|得知|问|听说|看见|欣赏") + who + act + quote + taste + thing
    )
    yield row(
        p("我爱听|我喜欢听|我想听|我喜欢|我想知道|我很好奇|我想|我乐意听|我最想听|我想问问")
        + who
        + p("说|讲|说说|聊聊|谈论|讨论|分享|讲讲|跟我讲|告诉我|提到")
        + p("你|你的|自己的|他自己的|自己|他们|你自己|大家|她|别人的|你是否|他是不是")
        + taste
        + p("开玩笑|调皮|偶尔开玩笑|玩游戏|答题|逗别人|卖关子|什么样的回答|讲笑话|给别人答题|这种风格")
    )
    actor = p("你|你|你能|你可以|你每次|你平时|你一上来就|你回答时|你会|你|你下次|听你|你跟我|||")
    yield row(feel + actor + thing, "preference", k, v)
    yield row(
        pron + p("喜欢|中意|偏好|希望|更喜欢|偏爱|爱听|还是喜欢") + actor + thing,
        "preference",
        k,
        "like",
    )
    yield row(
        p(
            "说错了，|我要改口，|我口误了，|我更正一下，|纠正下，|不是的，我说反了，|修正一下，|我说反啦|改口，|更正，|刚才说反了，|上句说错了，|我刚才说错了，|更正一下，|说反了|我得改口，|说错啦，"
        )
        + feel
        + actor
        + thing,
        "correct",
        k,
        v,
    )
    yield row(
        p("按|根据|照|回顾|回想|凭|参考")
        + p("我们|咱俩|咱们|你和我|我们俩|咱|咱们俩|你我|我俩|我们两个")
        + p("之前|过去|这几天|以往|以前|平常|这阵子|一直以来|最近|前些天|平日里|历来|刚才|这几次")
        + p(
            "的相处|相处的情况|的相处经验|的交流|的对话|的互动|聊天的情况|的聊天|相处下来|的聊天经历|聊天的经验|答题的经验|这些反馈|说过的话"
        )
        + p("，||，你觉得|，那你知道|，你猜|，你说")
        + p("我|我一般|我平常|我平时|我到底|我比较|我通常")
        + p("喜欢|更爱|更喜欢|爱听|偏好|偏爱|希望|更中意|会喜欢|爱")
        + p("你|你用|听你|你有|")
        + p(
            "什么答法|哪种回应|哪种回复|什么回答方式|你怎样作答|哪一类回答|哪种回答|怎么答题|哪种答题风格|哪样的答法|哪种答法|怎样的风格回答|怎样答题|哪种方式报答案|哪种方式回答|你怎么回答|什么样的回答"
        )
        + p("|吗|来着|？|呢|吧"),
        "query",
    )


def data(seed):
    old = [(d, 0.82 * w) for d, w in groups(510348)]
    norm = lambda t: "".join(c for c in t if c.isalnum())
    banned = blocked()
    hold = {norm(q) for items in [*NOVEL.values(), OUTSIDE] for q in items}
    rows = {}
    r = Random(seed)
    conflict = set()
    for _ in range(3600):
        for t, y in examples(r):
            if (
                len(t) > LIMIT
                or banned(t)
                or norm(t) in hold
                or t in conflict
                or any(t in d for (d, _), _ in old)
            ):
                continue
            if t in rows and rows[t] != y:
                rows.pop(t)
                conflict.add(t)
            else:
                rows[t] = y
    return [*old, ((rows, set(r.sample(sorted(rows), 1750))), 0.18)]


def run(seed=174133):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_object_fit.py",
            "interaction_object_audit.py",
            "interaction_recall_fit.py",
            "interaction_compare.py",
        ],
        NAME,
        PARENT,
        data(seed),
        seed,
        2330,
        0.00021,
    )


if __name__ == "__main__":
    run()
