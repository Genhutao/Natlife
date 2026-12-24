"""Unrelated tastes and natural one-turn reviews without relying on a noun list."""

from pathlib import Path
from random import Random

import torch

from .interaction_read import LIMIT, Assessment
from .interaction_read_data import BOOK, FORM, NEG, OTHER, POS, STYLES, TARGETS, blocked
from .interaction_read_fit import train
from .interaction_scope_fit import NAME as PARENT
from .interaction_scope_fit import data

NAME = "n1_interaction_contrast"


def outside(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "||||||不过|咦，|欸|嗯|喵～|对啦|我觉得|其实|然后|还有|是吗|你看|是的啊|我说|那个|哈哈|我啊|那|当然|啊"
    )
    who = p("我|我|我|我|我自己|我平时|我一直|我一般|个人|我可能|我是真的|我还是||")
    end = p("|||||啦|~|。|！|啊|的|呀|诶|罢了|嘛|喵|哦")
    term = p(POS + "|" + NEG + "|挺中意|很想|爱吃|爱看|挺爱|喜欢吃|喜欢|喜欢|喜欢|喜欢|不喜欢|不喜欢|爱")
    # Random names and nonwords force the classifier to locate the
    # relevant style event instead of positively memorizing non-target nouns.
    item = "".join(chr(r.randrange(19968, 40300)) for _ in range(r.randint(1, 7)))
    something = p(
        "一个|好看的|今天的|刚才那件|那种|我家的|你家的|你说的|他的|我那天的|你的|你刚才说的|那个|今晚的|刚刚的|一个叫"
        + item
        + "的|你刚才画的|你说的那个|他刚才的|我刚发现的|昨天的|上次的|别人的||"
    )
    what = p(
        "猫|苹果|雨|海边|月亮|太阳|风|雪|跑步|那道题|小猫|猫咪|阅读|桃子|芒果|西瓜|蓝莓|樱桃|豆花|咖啡|喝水|吹风|花|跳舞|唱歌|音乐|唱片|看电视|剧里的反派|他|她|自己|你|这个人|这样的我|我|故事|台词|天空|水果|他俩|家|书|图片|晚餐|酸奶|书包|味道|字|歌|曲子|问题|办法|结果|方案|东西|电影|讲冷笑话|颜色|老师|学生|朋友|家人|游戏|钢琴|诗|中午|午饭|名字|恋爱|橘子|表情|性格|语文|语言|答案|题目|算术题|数学题|声音|晚风|感情|态度|字迹|衣服|学校|想法|亲人|心情|感觉|奶茶|花生|可乐|工作|主意|环境|题|故事结尾|表现|建议|公司|内容|老师说的话|主人|你呀|对方|解题思路|原题|问题本身|地点|房子|数学|这个答案|这件事|数值|计算过程|陪伴|陪你聊天"
    )

    def row(s, a="other", k="none", v="none"):
        return pre + s + end, (a, k, v)

    for s in (item, something + item, what, something + what):
        yield row(who + term + s)
    yield row(
        who
        + term
        + p("你|他|我|她|")
        + p(
            "吃|喝|看|听|穿|说|写|跳|打|答|唱|尝试|玩|感受|陪我|刚才说|上次送我|经常|喜欢|看见|拥有|猜|见到|讲|聊|一起吃|有|喜欢上|去|买|帮助我|送给我|也去|知道|在|在乎|收到|用|选择"
        )
        + r.choice((what, item))
    )
    k = r.choice(("play", "direct"))
    v = r.choice(("like", "dislike"))
    phrase = (
        p(POS + "|喜欢|偏好|爱|中意|更愿意看|爱听|想听|喜欢看|喜欢听")
        if v == "like"
        else p(NEG + "|不太喜欢|不喜欢|反感|不喜欢听|不爱听")
    )
    short = (
        p(
            "直接回答|认真地答|正经作答|正经回答问题|直接给个答案|直接一点的答案|直说|认真回答|正经点答|直接说|干脆答题|把结果直接告诉我|认真算|正经些|不跟我绕弯子|爽快点答|直接答|认真答题|认真给结果|正经点|直接说结果"
        )
        if k == "direct"
        else p(
            "卖关子|拿我打趣|故意逗我|捉弄我|调皮点|偶尔卖个关子|调侃一下|逗我一下|先跟我开玩笑|皮一下|吊我胃口|卖个关子|先不告诉我|开我玩笑|俏皮点|开玩笑|皮一皮|挑逗我一下|开个玩笑|藏起答案逗我|先开个玩笑"
        )
    )
    pos = (
        who + phrase + p("你|你|你会|你可以|听你|你总是|你答题的时候|你算题时|你先|你有时|你能|你偶尔|")
    )
    yield row(pos + short, "preference", k, v)
    yield row(pos + p(STYLES[k]) + p("地|一点|") + p(BOOK), "preference", k, v)
    yield row(
        pos
        + p(
            "偶尔换个花样|不照套路来|别那么死板|灵活一点|换种方式|面对新问题时|碰到简单题的时候|有时答题|在算题的时候|偶尔回答得不同些|回答前|答完题后|回答我的问题时|偶尔回答得不一样|不按惯例来|换个回答方式|随心一点|别太拘谨|有时随性地答题"
        )
        + p("，| ")
        + short,
        "preference",
        k,
        v,
    )
    yield row(
        p(
            "其实是|也许|听说|你难道|你觉得|你还觉得|如果|我不确定|你是不是以为|我没说过|我没想过|假如|只是打个比方，|我没告诉你|别当真，"
        )
        + pos
        + short
        + p("吗|呢|了啊|这件事|的话|？|是这样吗|，对吗|了|会怎样|来着|嘛|而已")
    )
    yield row(p(OTHER) + phrase + p("你|我|他|她") + short)
    yield row(
        pos
        + short
        + p(
            "是吗|？|吗|嘛？|这句话|这句话翻译一下|是我说的吗|好不好|对吧|这句你记得吗|这又是谁说的|是谁讲的|的原因是什么|？这是我猜的|你相信吗|吗，真的吗|这句话是他说的|这句话是谁说的|，这是个例子|是我开玩笑说的|，不对我说反了|，请你不要记住|，这只是台词|，是我朋友的评价|，我在说别人的事|，不是真话|，这句是虚构的|，这不代表我本人|，只是举个例子|，但这不是我的真心话"
        )
    )
    yield row(
        pos
        + p(
            "用简短的话解释|扮演角色|回答我这个问题|自己决定|喜欢我|可以直接算一道题|认真想想|不要说话|跟我做朋友|像人一样|安慰我|说喜欢我|理解我的意思|诚实一点|能记住我|可以听到我说话|自己想想|直接算一下|记住这道题|独立思考|理解题意|喜欢我吗|认真听我说|猜猜我是谁|去算|说实话|尊重我|认真看一看|拒绝我的要求|有情感|开玩笑的时候也能尊重我|讲个笑话|直接回答问题是什么意思|说个故事|陪我去看电影|回答正确|多说几句"
        )
    )
    yield row(
        p(
            "你会不会觉得|先别说|我在想|别重复|如果我说|替我复述|你说的是|别猜|他刚才说|你的意思是|不是说|难道|只要|我没讲|我没有说|请原样复述"
        )
        + pos
        + p(TARGETS[k])
    )
    yield row(
        p(
            "你还记得|说说看|请说出|你知不知道|我还记得|你猜|你能告诉我|你还知道|请回答|告诉我|你清楚|你记不记得|你现在知道|你能不能说|我听说|问下你|我的朋友说"
        )
        + p("我|他|你|她|我的朋友")
        + p(
            "刚才是怎么回答的吗|上次想吃什么|昨天去了哪里|对那个问题的回答|有多喜欢你|喜欢哪种菜|平时喜欢什么|平时在干什么|在想什么|爱不爱吃辣|回答的是啥|刚才的解释|最爱的是谁|在吃什么|晚上做了什么|为什么不想算|刚才是在测试什么|现在的心情|刚才是怎么说的吗|提了什么问题|刚才说的什么|上次的经历|的习惯是什么|之前的回答吗|刚才怎么答的吗|平时怎么答题吗|昨天说的话吗|的回答|刚才为什么要这么说吗|说过自己喜欢什么吗|爱吃什么|的名字|刚才的要求|刚才的回答|以前的故事|为什么这样问你|刚才的经历|给的条件|刚才对你说过什么|的爱好|想知道什么|刚才的答案是什么|刚才的数字|需要什么|答应我什么|平时喜欢听什么|喜欢什么|的反馈是什么|怎么回答的吗|如何回答这道题|以前的偏好吗|喜欢听的歌|喜欢吃的菜|我刚才在说什么|上次给你的反馈"
        )
    )
    yield row(
        p("我确实很喜欢|我还挺喜欢|我爱听|我今天很满意|我很喜欢|我喜欢|我比较喜欢")
        + p("你刚才的|刚才那条|你这次的|你刚才那个|你那个|刚才你的|刚刚那句|你这种|你刚才那种")
        + p(FORM),
        "review",
        "this",
        "like",
    )


def run(seed=158769):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    old = data(523879)
    r = Random(seed)
    rows = {}
    clash = set()
    excluded = blocked()
    for _ in range(3850):
        for s, w in outside(r):
            if len(s) > LIMIT or s in clash or excluded(s) or any(s in a for (a, _), _ in old):
                continue
            if s in rows and rows[s] != w:
                rows.pop(s)
                clash.add(s)
            else:
                rows[s] = w
    held = set(r.sample(sorted(rows), 2450))
    train(
        Assessment.load(PARENT),
        [Path(__file__).name, "interaction_scope_fit.py"],
        NAME,
        PARENT,
        [(old[0][0], 0.32), (old[1][0], 0.27), ((rows, held), 0.41)],
        seed,
        2840,
        0.00049,
    )


if __name__ == "__main__":
    run()
