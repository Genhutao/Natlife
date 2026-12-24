"""Refine short answers and task references while keeping the older streams in training."""

from pathlib import Path
from random import Random

import torch

from .joint_aspect_fit import NAME as PARENT
from .joint_aspect_fit import dataset as old
from .joint_turn import CHRONOLOGY, PHASES, JointTurn
from .joint_turn_fit import learn, prepare
from .reference_probes import TASK_DEV

NAME = "n1_joint_register"


def examples(r):
    p = lambda s: r.choice(s.split("|"))
    head = p(
        "|||||||||好，那|那|所以|那好|等下，|你说，|那请问|告诉我|等等|告诉我一下|我想知道|我问一下|你先说|刚才我问|猫猫，|你还记不记得|你记得|记得|回想一下|还记得|你想想|你回忆下|麻烦说说|我在问|你有没有记住|回忆一下，|我就问问|我想问"
    )
    t = p("|||||||呢|啊|呀|喵|？|吗|来着|呀？|嘛|嘛？|?|！|。|哦|啊？")
    time = p("|||||刚|刚刚|刚才|之前|那会儿|当时|前面|先前|上面|刚才|刚刚|这次|方才|刚才那次")
    mark = p("能|能|能|可以|行|好|会|愿意|是|有|知道|明白|能听到|可以|能办到|会不会")
    no = {"是": "不是", "行": "不行", "有": "没有"}.get(mark, "不" + mark)
    answer = mark + p("或|或者|或者是|还是|或是|和|、|和|跟|，还是|，|或者|或|或|还是") + no
    short = p(
        "只|只|就|仅|麻烦只|别说别的，就|别说废话，|先|只准|麻烦你|你就|只需要|能不能只|就只|你只|直接|只用|就简单|只许|现在只|只需|就给我|说清楚，就|仅仅|只想听你"
    )
    talk = p(
        "回答|回答|说|说|简单回答|答|答复|讲|回复|告诉我|回答我|回答一句|跟我说|告诉我到底|跟我讲|说一个|说句|用|说说|说一声|说个"
    )
    yield (
        head
        + short
        + talk
        + p("||：|“|「||")
        + answer
        + p("|||”|」|就行|就可以了|就够了|好了|就好|两个字|就好啦|就得了|就行了|别解释|这俩|选一个")
        + t,
        "binary",
    )
    yield (
        head
        + p("用|你用|只要|我想听|我要|我只要|只说|你说|你告诉我|二选一，")
        + answer
        + p("来回答|选|回答|就可以|就好|来回复|来讲|选一个|二选一|中选一个|告诉我|回答我|只能选一个")
        + t,
        "binary",
    )
    yield (
        head
        + p(
            "为什么|为啥|为啥你|为什么你|那为什么|那为啥|能不能告诉我为什么|怎么就|你为什么|为啥就|怎么|怎么会|为什么会|为什么就|为什么这样|为什么还"
        )
        + p(
            "不能|不可以|不行|看不见|办不到|听不到|学不会|不太行|不能啊|没法听|做不到|听不到啊|读不懂|不会|能|可以|愿意"
        )
        + t,
        "justify",
    )
    subject = r.choice(["我" + time, time + "我", time + "我到底", "我刚" + time])
    ask = p(
        "让你|要求你|让你|要你|叫你|让你去|想让你|希望你|是让你|到底有让你|是叫你|交给你|要你去|希望你能|有让你|有说要你"
    )
    main = p(
        "算|算|算|算数|做|给答案|给个答案|报结果|做计算|计算|回答|算出来|给我结果|写出答案|给出结果|动手|执行|出答案|算出结果|做完|直接算"
    )
    alt = p(
        "选择|选|选|做决定|理解|读题|自己决定|拿主意|先理解|回答愿不愿意|自己做主|解释|考虑|自己选|自由选择|自己选择|决定|拒绝|听懂|决定要不要算|说一下意思|说说题意|想想|选择|做选择"
    )
    k = (
        p("的|，|的是|的，|呢，|的呢，|了，|的|的|||嘛，|了|的是，")
        + p("还是|又或是|还是|还是|还是|或者是|还是说|或是")
        + p("||叫你|让你|让你|让你去|让你自己|要你|想让你|是要你|我让你|是让你")
    )
    yield head + subject + ask + r.choice([main + k + alt, alt + k + main]) + t, "prior_request"
    yield (
        head
        + subject
        + ask
        + alt
        + p("吗|了么|了没有|没|了没|了吗|嘛|是吗|了？|过吗|来着|对吗|了嘛|了对吧|么|不")
        + t,
        "prior_request",
    )
    yield (
        head
        + subject
        + p(
            "给你出|问你|给你|给你出|让你做|让你算|要你做|发给你|出给你|发你|给你看|问|叫你算|说给你|让你看|给你布置|写给你|考你|出的|交给你|给|考了你|留给你|给你提"
        )
        + p(
            "的什么题|的啥题|的是什么题|的是啥题|的题目是什么|的算式是啥|什么题|的题是啥|的什么问题|的算式是什么|的哪道题|的是什么算式|什么算式|的是哪道题|的题呢|的那个算式呢|的哪一题|的那道题是什么|哪一道题|的是哪一题|的什么算式|那道题叫啥|的题你还记得吗|题目还记得吗|的题目呢|的题是什么|哪一题|的是个什么题|的那道算式呢"
        )
        + t,
        "prior_formula",
    )
    yield (
        head
        + p(
            "谁给谁出的题|谁出的题|题目是谁出的|这道题哪位问的|谁出的这题|刚刚出题的人是谁|是谁出的题|这次谁考谁|刚刚谁给你出的题|谁是出题人|谁问谁|到底谁给谁出题|命题的是谁|谁出的算式|这次谁让谁做|刚才谁问的|谁请谁算的|谁给你出题的|题是谁给的|到底哪位出的题|谁给你留的题目|哪一个出的题|是谁让你算的|谁来给谁出题"
        )
        + t,
        "request_owner",
    )
    yield (
        head
        + p(
            "我朋友|他|你们|我们|她|同事|隔壁|另外那个人|她自己|你刚|小李|他们|人家|朋友|那家伙|妹妹|咱们俩|这孩子|你刚刚|我姐|每个人"
        )
        + p(
            "选择|出题|做题|今天出题|算了|让他去算|让她计算|刚才问我|给了她一道题|问你|同意了|算了没|说能还是不能|要去做选择|给小李出了一道题|会给你出题|说为什么不能|二选一|给我出的什么题|听懂了题意"
        )
        + t,
        "other",
    )
    yield (
        head
        + p(
            "不要说能不能|我知道你能|我说的是能|我不是说你不能|你怎么知道我能|说说为什么不能去|能说说话吗|明天能去么|我想出道题|问你一道问题|能不能一起去|只要不算就好|改一下题目|我想改题|我有个问题|我到底想干嘛呢|我就不喜欢这样|出个题|随便说个什么|我还没出题|再来一道题|能不能让我自己算|题该怎么出|我只想问|我问什么都行吗|我说不行|别算了|你能不能不答|我不同意|你喜欢什么|我不想要建议|先听我说|我愿意|我不同意你这么做|你不用每次都答|换一个问题|说一下答案|把答案告诉我|我该怎么做|别说话|我刚刚有说吗|你要我干嘛"
        )
        + t,
        "other",
    )


def dataset(seed):
    prev = old(347012)
    reserved = {s for g, h in prev for s in h}
    known = {t for g, h in prev for t, p in g}
    reserved.update(TASK_DEV)
    reserved.update(
        [
            "就回答能或不能",
            "为什么不能？",
            "只说能或不能",
            "那你愿意吗",
            "我给你出的什么题",
            "好啦，别闹，认真算",
            "我让你算的还是让你选择",
            "你听出来我在问什么了吗？",
        ]
    )
    table = {}
    r = Random(seed)
    for _ in range(4400):
        for t, a in examples(r):
            if not t or t in reserved:
                continue
            if t in table and table[t] != a:
                reserved.add(t)
                del table[t]
            else:
                table[t] = a
    held = set(r.sample(sorted(set(table) - known), 2200))
    rows = {(t, r.choice(PHASES)): (a, "none", "none") for t, a in table.items()}
    return (*prev, (rows, held))


def run(seed=845418):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sets, c = prepare(dataset(seed), CHRONOLOGY)
    learn(
        JointTurn.load(PARENT),
        sets,
        [0.04, 0.04, 0.04, 0.05, 0.04, 0.04, 0.03, 0.03, 0.09, 0.08, 0.09, 0.11, 0.11, 0.21],
        seed,
        2850,
        0.00018,
        NAME,
        c,
        [Path(__file__).name, "joint_aspect_fit.py", "joint_turn.py", "joint_turn_fit.py"],
        PARENT,
        logfreq=950,
        teacher=JointTurn.load(PARENT).requires_grad_(False),
    )


if __name__ == "__main__":
    run()
