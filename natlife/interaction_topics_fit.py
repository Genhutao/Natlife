"""Preserve the semantic scope of follow-ups outside the task under review."""

from pathlib import Path
from random import Random

import torch

from .interaction_boundary_fit import INCIDENTS, streams
from .interaction_boundary_fit import NAME as PARENT
from .interaction_compare import NOVEL
from .interaction_domains import norm, public_data
from .interaction_object_audit import OUTSIDE
from .interaction_read import LIMIT, Assessment
from .interaction_read_data import blocked
from .interaction_read_fit import train

NAME = "n1_interaction_topics"


def shapes(r):
    def p(v):
        return r.choice(v.split("|"))

    def title():
        return "".join(
            r.choice(
                "星空朝月天灯秋溪木雪花水河山故叶光明雨云泉风草帆城小林遥远深南西湖夏蓝香树云亭新叶港川穗暖灯火春江石栖海"
            )
            for _ in range(r.randint(2, 4))
        )

    noun = p(
        "这次的试验|新课题|这次活动|学业|练习|旅行|答辩|排练|编程|绘画|翻译|调试|剧本|那场比赛|课后作业|新项目|计划|后面的活儿|新目标|讲稿|约定|那份合同|客户的消息|他们的讨论|准备的事|版本更新|写的歌|汇报|演示|你说的那件事|我们聊的事情|模型|表格|报告|新程序|需求|那个项目|会议|我那件事|我学英语这件事|画展|联赛|跑步|沟通|方案|工作|你的打算|这个安排|改稿|新角色|这项工作|对话测试"
    )
    task = p(
        "推进|接着干|着手|做|继续|安排|处理|回复|展开|进行|配合|执行|跟进|演|筹备|做准备|入手|开头|联系|规划|表述|开始|完成|帮我|写|讲|改|落地|动手|解决|分工|收尾|调整|跟他们说|回答他|发给对方|改进|分配|汇报|练习"
    )
    item = r.choice(
        (
            noun,
            noun,
            title(),
            title(),
            title() + "项目",
            title() + "那边",
            "我",
            "你",
            "我们",
            "她",
            "大家",
            "你们",
            "咱俩",
            "",
        )
    )
    when = p(
        "接下来|接下来|接着|下一步|然后|之后|这次|明天|下个月|这一阶段|新一轮|到时候|今天|这周|下个阶段|下回|后面|后续|下次|后天|这回|先|现在|往下|等会儿|明年|过几天|"
    )
    q = p(
        "怎么|应该怎么|怎么才能|准备怎么|打算怎么|你想怎么|想怎么|怎么|怎样|咋|该怎么|如何|准备如何|准备怎样|怎样才能|怎么去|你会怎么|你准备怎么|我要怎么|要怎么|一般怎么|是怎么|通常怎么|到底怎么|将怎么|究竟怎么"
    )
    lead = p(
        "|||||||||说说|请问，|那|你觉得|你看|我倒想知道|你知道|你记得|给我分析下|咱们|我想问问|对了|你有没有想过|还有，|好奇|你打算|我想知道|你能告诉我"
    )
    end = p(
        "|||||？|？|呢|呢？|呀|来着|啊|吗|比较好|呢，给我个主意|呢喵|你知道吗|更稳妥|啦|啊？|会比较好呢|好些|，说说你的想法|能说说吗"
    )

    def row(t, scope="other"):
        return lead + t + end, (scope, "none", "none")

    yield row(item + when + q + task)
    yield row(title() + when + q + task)
    yield row(title() + "接下来" + p("怎么|该如何|怎样|准备怎么|怎么|打算咋") + task)
    yield row(when + item + q + task)
    yield row(when + q + task + noun)
    yield row(
        item
        + p("平时|以前|之前|往常|一向|昨天|当时|一般|每次|上次|平常")
        + p("喜欢|希望|会|想要|想|想让我们|需要|更倾向|最爱|打算|偏爱|偏好|常常")
        + p("怎么|怎样|如何")
        + task
        + noun
    )
    yield row(
        p("我|你|我们|他|大家|她|咱们俩|我平常|我以前|我平时")
        + p("喜欢|更喜欢|中意|爱用|习惯|习惯于|擅长|想用|适合|应该选|一般用")
        + p("哪种|什么|哪一种|哪一类|啥|怎么样的|哪样的")
        + p("方式|方法|风格|技巧|语气|场景|模式|途径|手段|工具|计划")
        + p("去|来||")
        + task
        + noun
    )
    yield row(
        p("我|以前我|我平日里|我平常|我平时|我一直|我之前|我一般|平常我|平时我|我通常")
        + p("更爱|爱|喜欢|喜欢看|希望|喜欢听|希望你能|更喜欢|偏好|偏爱|更倾向于|想让|中意")
        + p(
            "你|你平时|你给我|你做题时|你算题时|你在答题时|你做算术时|你算数时|你答这类题时|你解题的时候|你算这种题时|你在报结果时"
        )
        + p(
            "怎么回答|怎么答题|怎么给出结果|怎么说答案|用哪种语气说结果|用什么样的方式作答|怎么回答问题|哪种答题方式|如何告诉我答案|怎么报结果|用什么口气答题|答题用哪种语气|怎样回复我|用哪种方式回答|怎么作答|怎么答"
        ),
        "query",
    )


def build(seed=218657):
    groups = [(d, 0.86 * w) for d, w in streams(943225)]
    excluded = blocked()
    locked = set(public_data())
    locked.update(norm(t) for v in [*NOVEL.values(), OUTSIDE, INCIDENTS] for t in v)
    rng = Random(seed)
    rows = {}
    for _ in range(2470):
        for t, y in shapes(rng):
            if len(t) > LIMIT or norm(t) in locked or excluded(t) or any(t in d for (d, _), _ in groups):
                continue
            if t in rows and rows[t] != y:
                raise ValueError("ambiguous generated phrase")
            rows[t] = y
    return [*groups, ((rows, set(rng.sample(sorted(rows), 1650))), 0.14)]


def run(seed=218657):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train(
        Assessment.load(PARENT),
        [
            Path(__file__).name,
            "interaction_boundary_fit.py",
            "interaction_domains.py",
            "interaction_subject_fit.py",
        ],
        NAME,
        PARENT,
        build(seed),
        seed,
        1620,
        0.00013,
    )


if __name__ == "__main__":
    run()
