"""Contrast the object of feedback, the result of an action and an open request.

Training uses independently generated turns. Regression phrases are excluded
even when they differ only in punctuation. No training example is read by the UI.
"""

from pathlib import Path
from random import Random

import torch

from .interaction_compare import NOVEL
from .interaction_object_audit import OUTSIDE
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import AFFIRM, COMPLAIN, FORM, NEG, POS, blocked
from .interaction_read_fit import train
from .interaction_subject_fit import NAME as PARENT
from .interaction_subject_fit import data

NAME = "n1_interaction_boundary"

# These diagnostics informed the contrast families. Do not train on the probes.
INCIDENTS = (
    "还是给我结果吧",
    "改口前我是什么心情来着",
    "你还记得我排除了哪个原因吗",
    "我喜欢你这么直接回答",
    "你清楚我的习惯是什么啊",
    "其实我想问问对方聊聊你的偏爱什么样的回答啦",
)


def samples(r):
    def p(s):
        return r.choice(s.split("|"))

    pre = p(
        "||||||||嗯|哦|对了|我问问|那|喂|哈哈|哎|其实|那你说|你说|好啦|请问|那好|话说|麻烦问下|我刚才想问|好奇|那好吧|那么|顺带问问|你先听我说|喵，"
    )
    end = p("|||||。|？|！|嘛|呢|啊|哇|喵|呀|来着|了吧|了吗|来着？|吗|呀？|不|吧|啊。|呢？|哈|一下")
    feel = p(
        "我|我|我个人|我还真|我其实|我自己|我挺|我非常|我一直|我真的|我也|我可|我倒是|我比较|我特别|"
    )
    like = p("like|dislike")
    aff = (
        p(AFFIRM + "|真合我心意|挺合我胃口的|我爱死了|我挺中意的|真不错|我挺喜欢")
        if like == "like"
        else p(COMPLAIN + "|我反感|我一点也不喜欢|我真不喜欢|我很不喜欢|我不想要")
    )
    preferred = p(POS if like == "like" else NEG)
    style = p(
        FORM
        + "|给我答案的方式|说出结果的方式|给结果的口气|答题时的语气|报数的方式|告诉我结果的方式|报答案的方式|答完那道题的语气"
    )
    past = p(
        "你刚才|你刚刚|你上一回|刚刚你|刚才你|你方才|你刚刚给我|你刚才给我|你刚刚算题时|你当时|上次你|前面你|之前你|你上题|你上一题|你刚才答题时|你刚才做题时|你方才给我"
    )
    result = p(
        "算出的|给出的|算到的|给的|得出的|求到的|报出来的|算出来的|写出的|回答的|念的|解出的|说的|求得的|求出的|推算的|算的|给我的|得到的|挑的|算出来的那个|报出的那个|求出的那个|算出的那个|算出来那串|给出来的这个|说出来的|推导的|算出来那个|报的"
    )
    obj = p(
        "数字|数|数|数|得数|结果|这个数|和|值|那个数|积|差|结论|那个数字|数字本身|答案|结果本身|小数|数值|总数|价格|乘积|商|总和|总价|算式|那道题|数目|答案本身|数额|数据|那个结果"
    )
    a = p(
        "你还记得|你能想起|你还知道|你能说说|请你回忆|记得|记不记得|你到底知不知道|回忆一下|你想得起来|我想知道|你记性怎么样，|还记得|你知道|我想问|你觉得|你晓得|你还清楚|你清不清楚|你知道不知道|你猜|想想|能说一下|你忘了|说说|||"
    )
    who = p(
        "我|我|我|我刚刚|我上次|我原本|我最初|我之前|我当初|我自己|我昨天|我上回|我前面|刚才我|我刚才|刚刚我|昨晚我|我一开始|我一向|我以前|我这次|我平常|我平时|我那次|我们|你自己|你|他"
    )
    time = p(
        "一开始|最初|之前|起初|原来|原先|刚才|刚刚|改口前|更正前|改口后|反悔前|改主意前|反悔后|当时|后来|平时|平常|今天|前天|昨天|今早|那天|方才|昨天早上|以前|那时候|上一次|最后一次|那会儿|刚认识时|上次聊天时"
    )
    thing = p(
        "原因|可能性|解释|计划|答案|想法|判断|条件|猜测|数字|办法|理由|动机|说法|做法|决定|日期|风格|内容|地方|例子|建议|人物|习惯|偏好|兴趣|结果|任务|问题|词|话题|选项|名字|台词|角色|物品|经历|要求|结论|疑问|心情|感觉|意图|心愿|语气|命令|口味|意愿|线索"
    )
    action = p(
        "排除过|否认了|否决了|否定了|排除了|改了|撤回了|提出了|问过|说过|确认了|选了|不认同|推翻了|拒绝过|承认了|去掉了|纠正了|没同意|说错了|说了|给谁说过|提出过|没有选择|强调过|说的|问的|提到过|想保留|忘了|没说过|选过|提了|留下了|想让你记住"
    )
    what = p(
        "什么|什么样的|哪种|哪一项|哪样|哪些|哪几个|哪一个|哪一类|哪一条|哪条|哪两种|哪一件|哪次|哪个|啥|哪几个|哪几种|哪类"
    )

    def row(t, s="other", k="none", v="none"):
        return pre + t + end, (s, k, v)

    yield row(past + result + obj + p("|||，|这点|这个东西|本身|啊，") + aff)
    yield row(past + result + obj + feel + preferred)
    yield row(feel + preferred + past + result + obj)
    yield row(
        past
        + p("的|那种|那个|这个|这样的|的那个|那次的|那种给我|那样的|那种|的这种")
        + style
        + p("||，")
        + aff,
        "review",
        "this",
        like,
    )
    yield row(a + who + action + what + thing)
    yield row(
        a
        + who
        + p("的|最开始的|当时的|平常的|刚才的|之前的|改口前的|一般的|平时的|自己的")
        + thing
        + p(
            "是什么|是啥|是什么样的|到底是什么|叫什么|是哪个|是怎样的|怎么样|究竟是啥|是什么来着|变了没有|有什么变化|是怎么回事|是哪些|是哪种|你记得吗"
        )
    )
    yield row(
        a
        + time
        + p("我|你|我自己|他|我们俩")
        + p(
            "是|是什么|当时是|最初是|是个|是怎样的|用的什么|处在什么|表现出什么|最喜欢什么|有啥|有哪种|是什么样的|在说什么"
        )
        + p(
            "心情|感受|情绪|感觉|想法|状态|喜好|心境|态度|身份|爱好|问题|目的|习惯|人|样子|意思|理由|需求|印象|答案|打算|希望|类型的人|变化"
        )
    )
    yield row(
        a
        + who
        + p("喜欢|更喜欢|爱|想要|偏好|会喜欢|喜欢听|平时喜欢|爱听|喜欢吃")
        + what
        + p(
            "电影|运动|声音|笑话|性格|活动|歌|游戏|人|小猫|颜色|风格的文章|说话的人|方式出门|故事|话|地方|菜|风格的画|说话风格的人|心情|语气的歌|风格的表演|表达方式的文章|东西|猫咪|场景|角色|读物"
        )
    )
    yield row(
        p(
            "那|快|还是|你还是|能不能|你能不能|帮我|麻烦你|能否|可不可以|赶紧|麻烦|请你|就|先|现在就|等一下，|改成|那就|现在|现在还是|这次|直接|再|好，|不，|好好好，|||"
        )
        + p(
            "把结果给我|给我个答案|说答案|说出结果|告诉我答案|帮我算|把得数说出来|算完|给我把它算了|接着刚才算|给我数字|说个数|快告诉我|告诉我吧|给出答案|直接告诉我|给我算一下|说结果|报结果|来个答案|告诉我结果|报数|把结果说一下|给我一个数字|给我结果|给答案|给出结果|告诉我得数|给我答案|把答案给我|给我报个数|给个数|给个结果|拿出答案|给我个结果|接着算|继续回答|给我看看|给我算出来|算一遍|再算算|算一下|说给我听|接着做|直接给我结论|把结果告诉我|我想要答案|回答我|按要求来|只要数字|只说结果"
        )
    )
    yield row(
        a
        + who
        + p(
            "为什么|怎么|干嘛|因为什么|为啥|怎么就|到底为什么|没让你|不是让你|为啥要你|让我|会不会|是否|是不是|真的是要|为什么要|刚才到底有没有"
        )
        + p(
            "给答案|不计算|不告诉你结果|回答|直接报答案|选这道题|叫你计算|要你复述|让你算|算结果|给出结果|先逗你|开玩笑|想让你拒绝|拒绝我|想让你逗我|在试探你|说了这句话|要求你这样回答|让你直接答|没有同意|改答案|换话题|先别说答案|调皮|卖个关子|算错了"
        )
    )
    yield row(
        p(
            "你自己|我同学|那个小孩|他|她|对方|别人|我朋友|我的室友|那位朋友|大家|你同学|父母|你自己到底|我家小猫|他们|她自己|别人家的孩子"
        )
        + p("爱|有多喜欢|喜欢|偏爱|喜欢看|偏好|不喜欢|更喜欢|会喜欢|想听|更想让我")
        + what
        + style
    )
    yield row(
        a
        + p(
            "我平常|平时我|我以前|我平时|我一贯|我通常|我平日里|我之前|我总是|我一向|我平日|我一般|我历来|我通常都|我日常|我过去|我"
        )
        + p("最喜欢|比较喜欢|喜欢|爱|希望|希望听|更喜欢|偏爱|偏好|爱听|常喜欢|更中意")
        + p("你|你用|你使用|听到你用|你以|你的|你哪一种|")
        + p(
            "哪种回答方式|哪种答法|哪种答题语气|什么答题风格|什么样的答法|怎么回答问题|怎样答题|什么口吻回答|哪类回答风格|用哪种语气答题|你怎么给我算题|怎么答题|怎么给我答案|怎么回答|哪种方式答复我|什么风格的回复"
        ),
        "query",
    )


def streams(seed):
    allgroups = [(d, 0.72 * w) for d, w in data(174133)]
    r = Random(seed)
    exclude = blocked()
    norm = lambda t: "".join(c for c in t if c.isalnum())
    ban = {norm(q) for group in [*NOVEL.values(), OUTSIDE, INCIDENTS] for q in group}
    items = {}
    conflict = set()
    for _ in range(3950):
        for s, label in samples(r):
            if (
                len(s) > LIMIT
                or s in conflict
                or exclude(s)
                or norm(s) in ban
                or any(s in a for (a, _), _ in allgroups)
            ):
                continue
            if s in items and items[s] != label:
                items.pop(s)
                conflict.add(s)
            else:
                items[s] = label
    return [*allgroups, ((items, set(r.sample(sorted(items), 2650))), 0.28)]


def run(seed=943225):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_subject_fit.py",
            "interaction_object_fit.py",
            "interaction_object_audit.py",
            "interaction_recall_fit.py",
            "interaction_compare.py",
        ],
        NAME,
        PARENT,
        streams(seed),
        seed,
        2960,
        0.000216,
    )


if __name__ == "__main__":
    run()
