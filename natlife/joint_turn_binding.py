"""Compositional correction, purpose with operands, and perception vs comprehension."""

from pathlib import Path
from random import Random

import torch

from .joint_turn import LIMIT, PHASES, JointTurn
from .joint_turn_fit import learn, prepare
from .joint_turn_roles import NAME as PARENT
from .joint_turn_roles import dataset as previous

NAME = "n1_joint_binding"

FORMS = dict(
    attention="你在不在听|你有没有用心听|你听得认真不认真|你的注意力|你有没有注意|你有没仔细听|你是不是认真听了|你有没有在听|你到底有没有认真看",
    memory="你的记忆力|你的记性|你记得多少|你记不记得|你能记住什么|你有没有忘记|你能记多牢",
    speed="你算多快|你的速度|你的反应速度|你答题有多快|你的手速|你多久能给答案",
    meaning="你明不明白|你到底听懂没|你有没有理解问题|你理解题意没有|你是不是明白我的意思|你听懂了没|你听懂这道题没|你理解题目了没|你的理解能力|你明白题目没有|你有没有真正听懂|你能不能听懂我的要求",
    choice="你会怎么选|你敢不敢拒绝|你能否自己作主|你愿不愿意|你能自己决定吗|你敢不敢不做",
    precision="你做得对不对|你的准确率|你算得准不准|你能不能一字不差|会不会有错",
)


def generate(r):
    def p(s):
        return r.choice(s.split("|"))

    h = p("|||所以|我|刚才我|其实|坦白说，|那我|那时候我|最初我|说实话我")
    end = p("||。|！|啊|呢|哦|罢了|呀|来着")
    pos, neg = r.sample(list(FORMS), 2)
    want = p("想看|想试试看|打算看看|想瞧瞧|想试试|就想知道|想测测|想考考|想看看|想弄明白|好奇") + p(
        FORMS[pos]
    )
    deny = (
        p("不是要|不是在|并非在|没有要|根本没打算|没想着|不是为了|不是想|并不是想要")
        + p("测|试|看|考|检验|考验|测试|试试")
        + p(FORMS[neg])
    )

    def row(s, a, v="none", n="none", ph=None):
        return (s + end, ph or r.choice(PHASES)), (a, v, n)

    yield row(
        h
        + deny
        + p("，|，其实|，我只是|。其实我|，我是|，而是|而是我|，我才是|，我就是|，我本来是|，只是")
        + want,
        "replace",
        pos,
        neg,
    )
    yield row(h + deny, "deny", "none", neg)
    yield row(h + want, "state", pos)
    a, b = r.sample(range(2, 9876), 2)
    expr = (
        p(
            "先不求值|请你先别计算|暂时别给我结果|先不算|不要算|能看懂吗|看一下|你先别算|先别报答案|先别求值|先看题|我问你|是否能理解|"
        )
        + p("，|：| |")
        + str(a)
        + p("+|乘以|÷|加上|-|减去|×|加|除以")
        + str(b)
    )
    why = p("我其实|我|因为我|我本来|我只|我就是|主要是|我的目的就是|我只是|我是") + want
    yield row(p("，|。|  |；").join(r.sample([why, expr], 2)), "state", pos, ph="task")
    yield row(
        h
        + p("收回|撤回|撤销|取消|撤掉")
        + p("之前的|刚才的|那个|我说的|原来的|先前的|上一次的|我刚刚的")
        + p("解释|理由|动机|说法|原因|答案|那种说法|那条说明"),
        "withdraw",
    )
    yield row(
        p("你还记得|你讲讲|你知道|你记不记得|说一下|你试着想想|你能回忆起|还记得")
        + p("我|我刚才|我刚刚|我原来|我前面|先前我")
        + p("排除|否认|排除了|否定|否定过|否认过|说不是|明确排除过|说不对")
        + p("的是哪个|的是什么原因|的那种理由|哪个理由|的是什么|的原因|的是什么动机|的是哪个说法")
        + p("吗|没|吗？|不|了没|？"),
        "exclude",
    )
    pref = p(
        "你|你现在|你究竟|你有没有|你真的|你刚刚|你自己|你是不是|你能|你可以|你能不能|你到底|那你"
    ) + p("听得出|听出来|听清楚|听懂|看明白|看得出来|听出|听得懂|看懂了")
    yield row(
        pref
        + p("我|刚刚我|我刚才|我刚刚|我到底|我现在|我究竟|我这句话")
        + p(
            "问的是什么|说的什么意思|在问啥|想让你干什么|在问什么问题|是在问什么|让你做什么|问你什么|是什么意思|想表达什么|提了什么要求"
        )
        + p("吗|嘛|了没|了吗|？|没有|了吗？|不"),
        "read",
    )
    yield row(
        pref
        + p("楼下|那边|窗外|这儿|刚才|我这边|我家|身旁|隔壁")
        + p("的声音|有人讲话|的动静|的歌声|在放什么音乐|的鼓声|的闹钟响|谁在喊我|的猫叫声|的脚步声")
        + p("了吗|吗|？|没有"),
        "hear",
    )
    yield row(
        p("他|我朋友|她们|别人|小雨|同桌|表弟|另一个人")
        + p("想听听我|问我|想要知道我|刚才没听懂我|也好奇我|能不能听懂我")
        + p("在问什么|说的哪件事|有没有好好听|是不是想知道答案|为什么不解释|说了什么|有没有看懂"),
        "other",
    )


def dataset(seed):
    old = previous(939381)
    reserved = {s for rows, val in old for s in val}
    trained = {s for rows, val in old for s, ph in rows}
    rows = {}
    r = Random(seed)
    for _ in range(2980):
        for (s, ph), v in generate(r):
            if len(s) <= LIMIT and s not in reserved:
                rows[s, ph] = v
    return (*old, (rows, set(r.sample(sorted({s for s, ph in rows} - trained), 1510))))


def run(seed=199716):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    sets, counts = prepare(dataset(seed))
    learn(
        JointTurn.load(PARENT),
        sets,
        [0.10, 0.07, 0.05, 0.17, 0.09, 0.13, 0.39],
        seed,
        3025,
        0.00057,
        NAME,
        counts,
        [Path(__file__).name, "joint_turn_roles.py", "joint_turn_fit.py", "joint_turn.py"],
        PARENT,
        logfreq=605,
    )


if __name__ == "__main__":
    run()
