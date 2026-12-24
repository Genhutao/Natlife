"""Learn what a deictic adverb refers to before updating the action policy."""

from pathlib import Path
from random import Random

import torch

from .interaction_contrast_fit import outside
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import (
    AFFIRM,
    COMPLAIN,
    NEG,
    OTHER,
    POS,
    STYLES,
    TARGETS,
    blocked,
)
from .interaction_read_fit import train
from .interaction_review_fit import NAME as PARENT
from .interaction_review_fit import lesson
from .interaction_scope_fit import data

NAME = "n1_interaction_tone"


def around(r):
    def p(s):
        return r.choice(s.split("|"))

    mood = p("like|dislike")
    actor = p(
        "你|你|你|你|你刚才|你刚刚|你刚才就|刚才你|你那会儿|刚刚你|你刚才答题时|你刚才回我时|你刚才算题时|小猫你|你这次|你这一回"
    )
    how = p(
        "这么|那么|这么|那么|这么|这么着|这般|像刚才这样|像你刚才那样|这么个|像刚刚那样|那么|像刚才那么|这回这样|刚刚那样|刚才那样|刚才这么|刚才那么"
    )
    feel = p("我|我|我|我|我真的|我倒是|我就|我还|我确实|本人|我其实|我还挺|说来我也|我一直|我好|") + p(
        POS if mood == "like" else NEG
    )
    response = p(AFFIRM if mood == "like" else COMPLAIN)
    intro = p(
        "|||||||好诶|哎呀|嗯|嗯，|我说，|就这样，|确实，|说实在的|不过，|这个嘛|说真的|行|嘿|哦哦|哎|就是|猫猫，"
    )
    end = p("|||||啦|嘛|耶|哇|呢|的|啊|呀|～|哦|！|。|的啦|唉|诶|呢喵")
    d = p(
        "直接|直接|干脆|直白|正经|爽快|严肃|简短|痛快|清楚|坦率|利落|认真|直截了当|干净利落|干脆利索|简洁|开门见山|简明|一针见血"
    )
    v = p(
        "俏皮|调皮|顽皮|可爱又调皮|幽默|爱逗人|淘气|风趣|有趣|诙谐|爱开玩笑|搞怪|皮|会逗我|会卖关子|能逗我"
    )
    verb = p(
        "答题|回答问题|回答|回答我|回话|回应我|解答|报答案|直接答我|发来答案|回答这道题|说答案|给结果|告诉我答案|告诉我结果|回复|答题目|算题|回我|说出答案|做这道题|给出结果|告诉我得数|答复|回我问题|回我的问题"
    )
    suf = p("|||地|的|来|地来|地给我")
    other = p(OTHER)

    def row(s, k=None, a="review"):
        return intro + s + end, ((a, k, mood) if k else ("other", "none", "none"))

    for k, w in (("direct", d), ("play", v)):
        what = how + w + suf + verb
        prep = actor + what
        yield row(feel + prep, k)
        yield row(feel + actor + how + p(TARGETS[k]), k)
        yield row(prep + p("，|！||啊，|这点|这一点|这种方式|这感觉|这样的答法|这风格") + response, k)
        yield row(
            feel
            + p(
                "你每次都|你平时|你以后|你一向|你常常|你一直|你答题时总是|你以后也能|你在今后都能|你平时也能|你一直都能"
            )
            + what,
            k,
            "preference",
        )
        yield row(feel + other + what)
        yield row(
            p(
                "你是说|干嘛以为|你怎么认定|你凭什么说|别以为|你什么时候听我说过|难不成|你该不会真以为|你从哪听来的|我说过|我怎么会说|我可没说|谁说过|啥时候说过|怎么可能说|我才没表示过|我没让你觉得|你能判断|你在猜|谁会想到|我想问你|她说|他觉得|假使|我没讲|我有说过|你听谁说的|你以为|你怀疑|我就是说如果|我没说|我可从来没说过|我不知道|请翻译|练习复述|假如|要是|请模仿|重复一下|重复|举个例子"
            )
            + p("|||“|：|「")
            + feel
            + prep
            + p("||了|吗|”|」|了吗|来着|啊？|了么|是不是|那句话|那个例子|呢|？|这句话|过吗")
        )
        yield row(
            feel
            + prep
            + p(
                "是他说的|那句话是她说的|是假设|是别人告诉你的吧|这句话怎么理解|这句话帮我重说一遍|，才怪|我说过吗|？做梦|，这是她说的|，假的|，我逗你的|这种话从来没说过|？你弄错了|这话别信|是例句|只是个例子|，我才没这么想|，我真说过这话吗|，这是哪来的结论|，可不是我说的"
            )
        )
        rest = p(
            "表达爱意|跟我道歉|拒绝我|拒绝你朋友|安慰我|夸奖别人|讲故事|写程序|说喜欢我|说不爱我|说你想我|介绍自己|解释自己的想法|说你爱我|说谢谢|给我讲道理|跟人相处|说你是谁|写代码|说喜欢小猫|对待同事|说你不开心|扮演反派|答应我|反驳我|承认错误|开导我|认错|说话伤人|说对不起|说实话|拒绝|说爱我|说你喜欢我|说爱|说不喜欢我|听我说话|直接拒绝我|说出来自己的想法|描述感情|回答他的问题|给别人算|帮同学答题|评价我|对我表白|评论那张照片|向我提问|提出建议|倾听|理解我|训练模型|回答别人的问题|演猫|给我取名字|写诗|表白|和她聊天"
        )
        yield row(feel + actor + how + w + suf + rest)
        yield row(actor + how + w + suf + rest + p("，||的样子|的方式，") + response)
        yield row(
            feel
            + p("他|她|他们|其他人|我自己|我同事|你昨天给别人|我朋友")
            + how
            + p(STYLES[k])
            + suf
            + verb
        )
        yield row(
            p(
                "你觉得我|我|你知道我|你以为我|你知道他|你觉得我自己|我到底|我是不是|他|他到底|我平时|你认为我"
            )
            + p(
                "喜不喜欢|喜欢不喜欢|会不会喜欢|是不是喜欢|一直喜欢吗|会喜欢|爱不爱|讨不讨厌|喜欢吗|喜欢还是不喜欢|到底喜不喜欢|是否喜欢|有说过喜欢"
            )
            + prep
            + p("||吗|？|的|了|来着|吗？")
        )


def dataset(seed):
    groups = data(523879)
    exclude = blocked()
    for func, amt, rs, weight in (
        (outside, 3850, 158769, 0.13),
        (lesson, 3690, 732118, 0.19),
        (around, 2480, seed, 0.43),
    ):
        r = Random(rs)
        rows = {}
        clash = set()
        for _ in range(amt):
            for s, w in func(r):
                if len(s) > LIMIT or s in clash or exclude(s) or any(s in a for (a, _), _ in groups):
                    continue
                if s in rows and rows[s] != w:
                    rows.pop(s)
                    clash.add(s)
                else:
                    rows[s] = w
        hold = set(r.sample(sorted(rows), 2450))
        groups.append(((rows, hold), weight))
    groups[0] = (groups[0][0], 0.13)
    groups[1] = (groups[1][0], 0.12)
    return groups


def run(seed=831937):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_scope_fit.py",
            "interaction_contrast_fit.py",
            "interaction_review_fit.py",
        ],
        NAME,
        PARENT,
        dataset(seed),
        seed,
        2050,
        0.00032,
    )


if __name__ == "__main__":
    run()
