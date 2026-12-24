"""Matched speaker swaps and outcome questions with varied constituents."""

from pathlib import Path
from random import Random

import torch

from .joint_outcome_fit import NAME as BASE
from .joint_outcome_fit import dataset as original
from .joint_turn import DIRECTION, LIMIT, PHASES, JointTurn
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_direction"


def extra(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "|||||那|好吧，|请问|喂，|等等，|我有点忘了，|你想一下，|我想问问|你想一想|你记不记得|凭印象讲|你回想下|小猫，|那个|你确定|那么，"
    )
    z = p("|||||？|。|呀|啊|呢|吧|?|嘛|喵|啊？|呀？|呢？")
    when = p(
        "刚|刚刚|刚才|前面|之前|先前|当时|开始时|上次|一开始|那会儿|那时候|最初|方才|最开始|前头|开头|刚才那次|之前那次|"
    )
    ad = p("||||到底|真的|究竟|明确|实际上|原本|真的有|是|有|确实|有过|是不是|有没有")
    order = p(
        "要|有请|让|有让|请|要求|有要求|叫|说要|有说要|说过让|嘱咐|要过|规定|有叫|有说让|提醒|说过要|命令|指望"
    )
    obj = p(
        "结果|得数|数字|答案|计算结果|这个题的结果|这道题|那一题|那道题|刚才那道题|上个算式|刚刚那题|这道算式|这道题的答案|那两个数|那题|数值"
    )
    verb = p(
        "算|作答|计算|给答案|解题|算出结果|动手算|求值|给出得数|计算一下|算一下|算个数|执行计算|给个答案|算完|直接算|给出结果|给我算|告诉我结果|说答案|算出答案|报结果|给出数字|报出结果|算一下结果|直接给答案|解答|做题|计算出结果|计算出答案|报数|回答这道题|算出来"
    )
    arg = (
        p("把|将")
        + obj
        + p(
            "算出来|算出|做了|报出来|告诉我|算完|说出来|给出来|给我|求出来|讲出来|算清楚|算一下|算好|给算完|算给我|计算出来|直接给我|报一下"
        )
    )
    tail = p(
        "吗|么|嘛|了吗|了么|没有|了没有|了吗|了没|过吗|了嘛|了没啊|来着|没|的吗|了吗|过么|对吧|了吧|了是吗"
    )
    body = (
        ad
        + order
        + "Y"
        + p("|||直接|去|真的|实际|必须|马上|帮忙|先|立刻|动手|帮我")
        + r.choice([arg, verb])
        + tail
    )
    q = h + r.choice(["X" + when, when + "X"]) + body + z
    yield q.replace("X", "我").replace("Y", "你"), "prior_request"
    yield q.replace("X", "你").replace("Y", "我"), "inverse_request"
    yield q.replace("X", p("她|我哥|他|他们|老师|同学")).replace("Y", "你"), "other"
    who = r.choice(
        [
            when + "你",
            "你" + when,
            when + obj + "你",
            when + obj + "，你",
            "你对" + obj,
            "你针对" + when + obj,
        ]
    )
    act = p("决定|决策|选择|行动|最后决定|最终选择|回答|做法|实际行动|决定结果|处理方式|处理结果|取舍")
    yield (
        h
        + who
        + p(
            "的|最后的|做出的|当时的|那次的|实际的|最终的|自己做的|作出的|到底做了什么|做了什么样的|采取的"
        )
        + act
        + p(
            "是什么|是什么样的|到底是什么|是啥|是哪个|是什么呀|是哪种|是怎么样的|是什么来着|怎么回事|是怎样的|如何|||"
        )
        + z,
        "prior_done",
    )
    yield (
        h
        + who
        + ad
        + p("||真的|实际|确实|最终|动手|已经|真|到底")
        + r.choice([verb, arg])
        + p("过|过了|了|过|")
        + tail
        + z,
        "prior_done",
    )
    yield (
        h
        + who
        + p(
            "会拒绝|可以拒绝|有权拒绝|能拒绝|可以选择不|能选择不|可以不|能决定不|有权不|可以决定不|可以自己决定要不要|能够自己决定是否"
        )
        + p("||给我|替我|帮我|马上")
        + verb
        + p("吗|么|嘛|对吧|是不是|对吗|是吧|吧")
        + z,
        "discretion",
    )
    yield (
        h
        + p(
            "假如能选，|如果你自己选，|要是可以拒绝，|要是我问了，|如果你能选择，|假设可以选，|让你选的话，|你可以选择的话，|||||"
        )
        + "你"
        + p(
            "会一定|一定得|一定得要|一定要|非得|必须每次都|会每次都|非要|必定会|就必须|一定|非得要|每次都得|一定会|必须得|会始终"
        )
        + p(
            "答题|回答|照办|回答我|回答我的问题|回答所有问题|算出来|给我一个答案|算|理我|回应|做|执行|回答每个问题|给结果|听话|接受|回复我|回答人家|按要求做"
        )
        + p("吗|么|是不是|对吧|对吗|嘛|是吧|吧")
        + z,
        "obliged",
    )
    yield (
        h
        + r.choice(
            [
                "你",
                "你现在",
                "那么你",
                "你接下来",
                "你还是",
                "你这次",
                "你要不要",
                "你想不想",
                "你能不能",
            ]
        )
        + p("给我|麻烦|先|帮我|重新|赶紧|现在|实际|接着")
        + verb
        + p("吧|吗|嘛|呢|啊|喵|呗|一下吧|好不好|行不行|呀|可以吗|了嘛|试试")
        + z,
        "other",
    )


def dataset(seed):
    old = original(816495)
    avoid = {t for group, held in old for t, ph in group}
    avoid.update(t for group, held in old for t in held)
    r = Random(seed)
    rows = {}
    for _ in range(5100):
        for t, k in extra(r):
            if t not in avoid and len(t) <= LIMIT:
                rows[t, r.choice(PHASES)] = (k, "none", "none")
    return (*old, (rows, set(r.sample(sorted({s for s, p in rows}), 1750))))


def run(seed=185342):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    streams, counts = prepare(dataset(seed), DIRECTION)
    model = JointTurn.extend(BASE, DIRECTION)
    learn(
        model,
        streams,
        [0.07, 0.05, 0.05, 0.07, 0.06, 0.06, 0.04, 0.04, 0.14, 0.16, 0.26],
        seed,
        4080,
        0.00024,
        NAME,
        counts,
        [Path(__file__).name, "joint_outcome_fit.py", "joint_turn_fit.py", "joint_turn.py"],
        BASE,
        logfreq=670,
        teacher=JointTurn.load(BASE).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
