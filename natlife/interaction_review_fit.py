"""Contrast revoking an evaluation with retracting a motive or testing a question."""

from pathlib import Path
from random import Random

import torch

from .interaction_contrast_fit import NAME as PARENT
from .interaction_contrast_fit import outside
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import FORM, OTHER, TARGETS, blocked
from .interaction_read_fit import train
from .interaction_scope_fit import data

NAME = "n1_interaction_review"


def lesson(r):
    def p(s):
        return r.choice(s.split("|"))

    h = p(
        "||||||你看|那么|那|其实|话说|等等|不是啊|那你说|你知道|对了，|小猫，|喵|好吧|听着|所以|不过|那好"
    )
    end = p("|||||。|呢|呀|好不好|嘛|啊|喵|吧|！|~")

    def row(s, a="other", k="none", v="none"):
        return h + s + end, (a, k, v)

    t = p(
        "刚才说的|上次的|前面那个|上回的|之前那个|我刚才|上次|这个|刚才的|那个|先前的|刚刚的|刚刚那条|刚才那份|刚才那条|刚才那个|我的|我方才的|上面那个|上面的|前面的|前一条|先前的"
    )
    about = p(
        "理由|数字|答案|动机|原因|解释|假设|任务|推测|结论|问题|意见书|看法|想法|推断|猜测|联系方式|指令|那个名字|台词|故事|例子|想象|比喻|约定|建议|称呼|位置|计划|条件|身份|回答|聊天内容|记录|故事|逻辑|时间|天气|判断|意思|经历|结果|话题|题目"
    )
    related = p(
        "评价|反馈|答题偏好|偏好|风格偏好|答题意见|关于答题方式的反馈|对你风格的评价|答题反馈|反馈意见|回答方式的反馈|对答法的评价|语气偏好|说话风格偏好|关于你答法的反馈|答复风格的评价|回答风格的反馈"
    )
    act = p(
        "不要记了|不算|我撤销了|我收回|别记了|不要记|忘掉|能不能忘掉|作废吧|就当我没说|可以忘掉了|撤了|撤回吧|收回吧|不算了|撤回|给我忘掉|不用记了|撤掉|别再记了|我撤回|别再记着了|请帮我撤回"
    )
    yield row(t + about + act)
    yield row(t + related + act, "withdraw")
    yield row(
        p(
            "别撤回|我没撤回|我不是说要撤回|没让你收回|假如我撤回|我并没有撤销|她想撤回|他说要取消|你能记住|你以为我撤回|要是我收回|我没说要撤回|我想知道我之前有没有撤销|请你复述撤销|我从未收回|为什么要取消|你记得"
        )
        + t
        + related
    )
    yield row(
        p("是他要|她说要|我不想|别替我|你问我是否|我没说|我没打算|他说|我不打算|我没让你|如果|我不是说")
        + act
        + t
        + related
    )
    q = p(
        "你|你觉得|你知道|你认为|猜猜看|你说|你想过|你记得|你觉得我|我|我|我平时|我一般|平时我|那我|你说我|你知道我|你觉得我平常|你自己|你自己觉得|她说我|他|别人|"
    )
    k = p("direct|play")
    obj = p(TARGETS[k])
    act = p("你|你刚才|你下次|你现在|你每次|你平时|你一直|你以后|你总是|刚才你|你也|你能|")
    yield row(
        q
        + p(
            "喜不喜欢|爱不爱|喜欢不喜欢|讨不讨厌|喜欢还是不喜欢|不喜欢还是喜欢|有没有说过喜欢|是不是喜欢|是否喜欢|想不想听|难道喜欢|会喜欢|是不是不喜欢|比较喜欢吗|难不成喜欢|想过喜欢|爱还是不爱|会不会喜欢|喜不喜欢听|我是否喜欢|我是不是真的喜欢|我是不是特别喜欢|我到底喜不喜欢|会不会希望|不喜欢吗|会不会不喜欢|希望不希望|是否不喜欢"
        )
        + act
        + obj
        + p("||||了没|呀|吗|来着|？|呢|了吗|不")
    )
    yield row(
        p(
            "我不知道|你忘了|你忘没忘|你还记得|你觉得|你是不是以为|你怎么知道|难道|谁说|你知道|你真以为|你为什么觉得|谁告诉你|你居然觉得|你怎么会认为|我没说|我没说过|我没讲过|我并没有说|我怎么可能|我什么时候说过|你有没有想过"
        )
        + p("我|他|谁|有人|我自己|大家")
        + p("喜欢|不喜欢|爱|不爱|乐意|觉得|希望|讨厌|更喜欢")
        + act
        + obj
        + p("吗|呢|嘛|是吗|？||来着|过")
    )
    w = p(
        "一般|一向|平常|平时|以前|平日|过去|平日里|平日里更|原来|平时比较|通常|平常都|之前|一直|平时更|平时会|一贯|平时最|一向最|往常"
    )
    yield row(
        p(
            "我"
            + w
            + "|我"
            + w
            + "|"
            + w
            + "我|你知道我"
            + w
            + "|你还记得我"
            + w
            + "|你觉得我"
            + w
            + "|我"
            + w
        )
        + p("喜欢|喜欢|希望|喜欢听|希望听|爱听|喜欢看|偏好|想让|更喜欢")
        + p(
            "你怎么答|你怎么回答我|你如何回答问题|你的哪种回答风格|你怎么作答|你怎么答题|你用哪种语气回应|哪种回复方式|你怎么回应|你怎么回答问题|你怎么给我答案|你用怎样的语气回答|你怎样算题|你怎么答复|你哪种回答方式|你怎么回我|你直接回答还是先逗我|你认真还是俏皮|你用什么风格答题|你用什么方式答我|你怎么答这类问题|你以什么样的方式回答"
        )
        + p("||吗|呀|呢|来着|？|吗？|嘛"),
        "query",
    )
    yield row(
        p(
            "你"
            + t
            + "|你刚刚的|刚刚那条|刚才那种|你刚才那个|你刚才那种|你刚刚这个|你那种|你这样的|这种|刚才那个|你这么个|刚刚你这种|你的这种|你这种|你这样的"
        )
        + p(FORM)
        + p("我|我个人|我其实|我可|我真的|我还是")
        + p(
            "不大喜欢|不怎么喜欢|没那么喜欢|受不了|不太爱|并不喜欢|不是很喜欢|一点都不喜欢|非常讨厌|特别不喜欢|不满意|有点反感|实在不喜欢|不喜欢|挺烦的|没法接受|很不喜欢|挺讨厌"
        ),
        "review",
        "this",
        "dislike",
    )
    yield row(
        p(
            "你知道|好奇|我想知道|你说|你猜|我不清楚|很难知道|还记得|你喜不喜欢|你还记得|我喜欢|我说|请问|不知道"
        )
        + p(OTHER)
        + w
        + p(
            "喜欢你怎么答题|喜欢什么回答|爱听你讲笑话|对你评价如何|偏好哪种回答|希望你怎么回答|喜欢什么样的回复|喜欢你什么样的风格"
        )
    )
    yield row(
        p("我今天|我平常|我一般|我|嗯|当然|我说|有人|我平日|我现在|我确实|我一直")
        + p("爱吃|喜欢吃|最喜欢|讨厌|喜欢听|不爱|比较喜欢|爱|喜欢|很喜欢|好喜欢|喜欢|喜欢|不太喜欢")
        + "".join(chr(r.randrange(19968, 42000)) for _ in range(r.randint(1, 6)))
    )


def run(seed=732118):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    groups = data(523879)
    exclude = blocked()
    for func, amt, rs, weight in ((outside, 3850, 158769, 0.25), (lesson, 3690, seed, 0.39)):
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
    groups[0] = (groups[0][0], 0.20)
    groups[1] = (groups[1][0], 0.16)
    train(
        Assessment.load(PARENT),
        [Path(__file__).name, "interaction_scope_fit.py", "interaction_contrast_fit.py"],
        NAME,
        PARENT,
        groups,
        seed,
        2390,
        0.00039,
    )


if __name__ == "__main__":
    run()
