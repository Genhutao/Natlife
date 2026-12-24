"""Replay all endorsement types while sharpening local time and object binding."""

from pathlib import Path
from random import Random

import torch

from .interaction_read import LIMIT, Assessment
from .interaction_read_data import NEG, OTHER, POS, TARGETS, blocked
from .interaction_read_fit import train
from .interaction_tone_fit import NAME as PARENT
from .interaction_tone_fit import dataset

NAME = "n1_interaction_recall"


def sample(r):
    def p(s):
        return r.choice(s.split("|"))

    k = p("direct|play")
    v = p("like|dislike")
    word = p(
        TARGETS[k]
        + (
            "|直接报结果|直接说结果|一下就说答案|答得简明|先给结果再解释|直说结论"
            if k == "direct"
            else "|开下玩笑|先逗一下|皮一下再给结果|先卖关子|逗我两句|打个趣"
        )
    )
    pron = p("我|我|我|我更|我倒是|我挺|我个人|我会|我还是|我就|我只|我比较|我其实|我可能更|")
    mood = p(POS if v == "like" else NEG)
    h = p(
        "|||||我说|话说|老实说|嗯|喂，|嗯，|嗨|啧|好吧|行|额|不过|我啊，|咋说呢|坦白说|说实话，|哎呀|行吧|猫猫|那个，"
    )
    end = p("|||||呀|耶|一点|吧|！|诶|啊|喔|哎|～|的|嘛|呢|。")
    prefix = p(
        "你|你|你|你能||你先|你一上来就|你能先|你回答时|你在回答前|你可以|你回答问题时|看到你|听你|你在算题时|你自己|"
    )
    sign = pron + mood
    how = p(
        "的方式|的感觉|的做法|的态度|这种方式|那股劲|那种回答|这种回应|那套|这种答法|那样的风格|那样的回答|这样的说法|的答法|这个做法|的语气|的答题方式|的那种方式|那样说|这样的表达|这个习惯||||"
    )
    when = p(
        "就是今天|就这回|仅这次|只有这次|这一次|就这一回|暂时|这一次呢|今天|这回|这一回|本次|这次|这次|这回先|现在|此刻|就现在|就这一题|这道题|这一道|这一题|这一次答题|就目前|就这道题|这次答题|只限今天|这次的话|这两分钟|这一轮"
    )
    last = p(
        "刚才|刚刚|上次算题时|刚才算题时|刚才解答的时候|上题|刚才那次|刚刚回答时|刚才那回|前一刻|刚刚那一下|上一题|刚才答题时|刚才答我的时候|刚才回复的时候|刚才给我答案时|方才|前面|上次|刚刚那次"
    )
    past = p(
        "你" + last + "|" + last + "你|" + last + "你给我|" + last + "|" + last + "你先|你在" + last
    )
    rel = p(
        "这样|那样|那种|这样子|那种先|那样先|那种|那般|这样|这种|这个|那么|这么|那么|那种|那种直接|这样的|那样的|||"
    )
    other = p(OTHER)

    def row(s, a="other", kind="none", feeling="none"):
        return h + s + end, (a, kind, feeling)

    yield row(when + sign + prefix + word, "temporary", k, v)
    yield row("我" + when + mood + prefix + word, "temporary", k, v)
    yield row(
        when
        + pron
        + p("想听|希望|想看|想要|想让|愿意听|希望听|比较喜欢|更喜欢|更想看|比较想听|希望能听到|只想听")
        + prefix
        + word,
        "temporary",
        k,
        "like",
    )
    yield row(sign + past + rel + word + how, "review", k, v)
    yield row(sign + p("你|") + last + rel + word + how, "review", k, v)
    actual = sign + prefix + word + how
    yield row(actual, "preference", k, v)
    yield row(
        p(
            "你以为|你又觉得|你何时听我说过|我刚刚说的话是|我压根没说过|请你翻译|别因为|真以为|怎么可能是|他说|她回答|大家都以为|为什么认为|如果|没说过|你忘了我没说过|我是不是说过|我好奇|我说过|我哪次说过|你一定觉得|我没说|你认为"
        )
        + p("|||“|：")
        + r.choice([actual, sign + past + rel + word + how, when + sign + prefix + word])
        + p("吗|？|了|”|过吗|这种话|这句话||是真的|是吧|吗？|？|这句话吗")
    )
    yield row(
        other
        + p(
            "说|的观点是|的原话是|跟我说|才说过|刚才说|讲|她说|告诉我|给我转了一句|给我留言|给我发来|在笔记里写"
        )
        + p("||“|：|「")
        + actual
        + p("||”|」|，我可没说过|，问问你怎么看|，我不这么觉得|这话你信吗")
    )
    yield row(
        p(
            "你怎么会|你能否|你不是说要|我请你|你能不能|我让你|你愿不愿意|能不能|你是否|你答应|给我|现在|我现在让你|快|我让你|我在测试你能不能|我看看你能不能|今天让你|我想看看你会不会"
        )
        + p("你|先|现在|就|这次|这次先|直接||")
        + word
        + p("吗？|了|？|试一试|试试|吧|来一下|的|给我看看|不|了嘛|行不行|呢|可以吗|||")
    )
    yield row(
        when
        + sign
        + prefix
        + p(
            "直接念出来|帮我解释|评价他|关心我|看风景|直接说爱我|听我讲故事|认真学习|开你的车|安慰我|逗我家的猫|看我写题|帮她回答|好好说话|调皮的小猫|认真听我说|自己算题|认真照顾自己|逗猫|主动提出问题|这么直接地表白|认真写代码|认真道歉|认真听|吃桃子|给我讲笑话|直白地说爱|直接拒绝|直接告诉她|和他一起开玩笑|跟小朋友开玩笑|对话|你扮演的猫|我自己|看电影|开玩笑的人|讲你的往事|给我讲一个笑话|小狗"
        )
    )


def streams(seed):
    groups = dataset(831937)
    groups = [(d, w) for (d, _), w in zip(groups, (0.18, 0.16, 0.12, 0.13, 0.22), strict=True)]
    r = Random(seed)
    exclude = blocked()
    rows, clash = {}, set()
    for _ in range(3100):
        for t, y in sample(r):
            if len(t) > LIMIT or t in clash or exclude(t) or any(t in a for (a, _), _ in groups):
                continue
            if t in rows and rows[t] != y:
                rows.pop(t)
                clash.add(t)
            else:
                rows[t] = y
    test = set(r.sample(sorted(rows), 2200))
    groups.append(((rows, test), 0.19))
    return groups


def run(seed=241763):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_tone_fit.py",
            "interaction_scope_fit.py",
            "interaction_contrast_fit.py",
            "interaction_review_fit.py",
        ],
        NAME,
        PARENT,
        streams(seed),
        seed,
        2280,
        0.000235,
    )


if __name__ == "__main__":
    run()
