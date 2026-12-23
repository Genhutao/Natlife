"""Contrast the name bearer, the one asking, and the person curious about identity."""

from pathlib import Path
from random import Random

import torch

from .joint_turn import LIMIT, PHASES, JointTurn
from .joint_turn_binding import NAME as PARENT
from .joint_turn_binding import dataset as previous
from .joint_turn_fit import learn, prepare

NAME = "n1_joint_identity"


def generate(r):
    def p(s):
        return r.choice(s.split("|"))

    h = p("||||那|那么|所以|好吧|要不|你说|请问|对了|顺便问下|那现在|那请问|但是|、|我问问")
    tail = p("||呀|。|~|呢|？|！|嘛|吗？|啊|哇")
    subject = p(
        "你|你|你自己|你现在|你也|你还|你难道|你真|你真的|你就|你会不会|你到底|那你|你是不是|你有没有|你会|"
    )
    target = p(
        "我是谁|我的身份|我到底是谁|我这个人是谁|我叫什么|我是谁啊|我的称呼|我的名字|我叫什么名字|我叫什么来着|我的姓名|我究竟是谁|我本人是谁|我的昵称|我叫什么名"
    )
    q = p("吗|啊|嘛||么|不|没|吗|呢|没有")

    def row(s, a):
        return (h + s + q + tail, r.choice(PHASES)), (a, "none", "none")

    want = p(
        "好奇|想知道|想不想知道|不想知道|不好奇|想知道|想问问|想听听|有没有兴趣了解|真的不想知道|不想了解|想要知道|想弄清楚|好不好奇|有兴趣知道|可想知道"
    )
    know = p(
        "记得|知道|还知道|还记不记得|明白|了解|记不记得|还记得|知道不知道|忘了|清楚|知道|能想起|记起|晓得|知道不"
    )
    yield row(subject + want + target, "interest")
    yield row(
        subject
        + p("想|想不想|不想|可想|想要|有没有兴趣|愿意|想不想多|有兴趣|可以")
        + p("认识|了解|了解一下|认识一下|多了解一点|深入了解|结识")
        + p("我|我呀|我这个人|我本人|我自己"),
        "interest",
    )
    yield row(subject + know + target, "peer")
    yield row(
        p("他|我哥|小王|邻居|我同事|她|爷爷|我妈|我朋友|大家|别人|人家|室友")
        + p(want + "|" + know)
        + target,
        "other",
    )
    yield row(
        subject
        + p(know + "|" + want)
        + p(
            "你是谁|他是谁|我是谁的朋友|你叫什么|你自己的名字|我的朋友是谁|他叫什么|她的名字|对方是谁|谁是你|我们是谁|那个人是谁|你自己是谁|那只小猫叫什么|我是谁的同桌|谁给我起的名字|我的名字有什么含义|我是谁带来的|我的名字怎么写|我叫什么不重要|我是谁的同学"
        ),
        "other",
    )


def dataset(seed):
    old = previous(199716)
    reserved = {s for rows, val in old for s in val}
    trained = {s for rows, val in old for s, ph in rows}
    rows = {}
    r = Random(seed)
    for _ in range(2850):
        for (s, ph), v in generate(r):
            if len(s) <= LIMIT and s not in reserved:
                rows[s, ph] = v
    return (*old, (rows, set(r.sample(sorted({s for s, ph in rows} - trained), 1510))))


def run(seed=882613):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    sets, counts = prepare(dataset(seed))
    learn(
        JointTurn.load(PARENT),
        sets,
        [0.09, 0.06, 0.05, 0.16, 0.1, 0.15, 0.17, 0.22],
        seed,
        1690,
        0.00029,
        NAME,
        counts,
        [Path(__file__).name, "joint_turn_binding.py", "joint_turn_fit.py", "joint_turn.py"],
        PARENT,
        logfreq=422,
    )


if __name__ == "__main__":
    run()
