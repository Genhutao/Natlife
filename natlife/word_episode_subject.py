"""Refine subject, modality and tense for anaphoric follow-ups to a completed act."""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .neural_dialogue import restore
from .word_episode_fit import (
    LIMIT,
    ROOT,
    SCHEMA,
    SOCIAL_DEV,
    TASK_DEV,
    Episode,
    Voice,
    all_examples,
    audit,
    config,
    data,
    digest,
    examples,
    moments,
    normalize,
    pack,
    probes,
    prompts,
    score,
    signature,
    sounds,
    target,
)
from .word_episode_fit import NAME as PARENT

NAME = "n1_word_episode_subject"


def variants(r):
    p = lambda s: r.choice(s.split("|"))
    h = p(
        "||||||||||就是|那|所以|你说|好嘛，|还有，|先等等，|只想问下，|那你|嗯，|我好奇，|对了，|好听，|你知道|不对，|我问下|给我讲讲|我刚才是问|你记得|我想知道|我想问问|我就是想知道|你到底|能否说说|我说啊，|哈哈，|你还记得|告诉我|想问下|跟我说下|说一下|说说"
    )
    e = p(
        "|||||||啊|呢|吧|啦|呀|嘛|呗|嘛？|来着|了|咯|啊？|吗|呀？|呀！|行吧|来着|好吗|哦|！|。|~|？|？|呢|么|哄我|好不"
    )
    you = p(
        "你|你|你|你们|她|大家|你妈|你同事|他|我|你平时|你最|你平常|那个女孩|人们|小雨|小猫|隔壁|他家猫|你的朋友|谁|她们"
    )
    noise = p(
        "声音|动物叫|叫声|声音|猫叫|鸭叫|响声|歌|铃声|动物|猫|东西|乐器|动物的声音|猫咪|歌曲|音乐|叫法|话|小狗"
    )
    yield (
        h
        + you
        + p(
            "爱|喜欢|比较喜欢|最爱|讨厌|更爱|愿意|想|会|会不会|会喜欢|能不能|愿不愿意|可以|希望|最想|想不想|为什么喜欢|为什么不爱|觉得应该"
        )
        + p("听|听|学|模仿|听到|听见|发出|猜|学学|再听|先听听|变成|看")
        + p("什么|啥|哪种|哪类|哪一种|怎么样的|多少种|哪个")
        + noise
        + e,
        "none",
    )
    yield (
        h
        + p(
            "我|我|他|它|她|那个同学|他们|小鹿|小猫|楼下的狗|你家那只猫|那只猫|我家狗|我家猫|窗外|我朋友|小陈"
        )
        + p("刚刚|刚才|之前|上次|早上|今天|一共|刚刚一共|在门口|第一回|起初|后来|又|")
        + p("叫了|学了|模仿了|说了|唱过|喊了")
        + p("几次|几下|多少遍|几声|几遍|多少声|几回|什么声音|什么动物")
        + e,
        "none",
    )
    yield (
        h
        + p("我|你|他|小狗|那姑娘|她|他们|它|刚才你|刚才她|那个女孩")
        + p(
            "干嘛|怎么|为什么|为啥|想不想|以后能不能|是不是要|可以|喜欢|愿意|能|会|让你|怎么不|不可以|能否|能不能|要不|要不要"
        )
        + p(
            "叫几声|唤几次|再来几下|叫几次|学两声|学谁叫|学哪种动物|叫一下|叫我两声|学什么声音|学什么动物"
        )
        + e,
        "none",
    )
    # Negated requests and quoted commands never license replay.
    yield (
        h
        + p(
            "不要|不许|别|不想让你|我都说了别|我不希望你|没叫你|不是要你|她叫我|我问她|老师让你|我没让你|我没说要|不是让你|我家小孩想|她想让你|重复一下：|复述：|她说："
        )
        + p("再来|继续|接着|接着来|再叫|再喊|继续叫|叫|再学|模仿|再学着叫|再试")
        + p("一声|两次|一回|一下|三声|三次|两下|两遍|三遍")
        + e,
        "none",
    )
    yield (
        h
        + p("我|他|你|她|我自己|它|我可能|小满|老师|就|我才|那我")
        + p(
            "不给你算|就不给你算|偏不告诉你|不替你算|不帮你算|不想给你算|不给答案|不要给我钱|不给你答案|不愿意回答|不喜欢做题|不告诉你答案|不想给你结果|先不跟你说|不告诉你|暂时不说了|不太想听|不说这个|不许你去算计他|不想帮你|不让你走|不想算了我累了"
        )
        + e,
        "none",
    )
    yield (
        h
        + p(
            "我喜欢|我听见了|你爱听|你说你喜欢|你不喜欢|你回答|她说了|你问我|我问你要|他想知道|你爱不爱|我想听你讲|你说的是|我想要|我想听|先解释|请你告诉我|你能理解"
        )
        + p(
            "叫声|那个声音|所有声音|我的声音|什么歌|哪首歌|这道题|给我唱首歌|我的问题|他们两个|这首歌唱了几遍|几个数字|这两个字|你是谁|题目|你的称呼|几点|两句话的关系|我的名字|前面的话|这两个东西|不同动物的声音|这两个声音|这两件事情|代号的由来"
        )
        + e,
        "none",
    )
    yield (
        h
        + p(
            "我都说了|我想说|我说明白一点，|我希望你|我是说你|只是想看你理解了没，|这道题你|你看懂就行，|先看题，|那题|记住就好，|这回你|你暂时|我说了|不用急，|看懂了就好，|刚才那个|咱|我说的是|你只用理解就好，|嗯，你|"
        )
        + p("先别|先别|先不要|别|不要|不要给我|先不|不用|先不用|不必|暂时不用|暂时不|先别给我|不许")
        + p(
            "算出来|做题|给我算|给我答案|把答案说出来|告诉我结果|说出答案|给我结果|说答案|算|算|算了|计算|讲答案|把结果说出来|解出来|开算|说结果|解答|报答案|说答案了|说答案"
        )
        + e,
        "withhold",
    )
    yield (
        h
        + p(
            "我说的|我刚才说的|咱们|之前的|刚才的|你听到的|我出的|原先的|原|这个|原来那|我给的|这道|我刚才那道|你说的这道|我刚出的|这次|之前那道"
        )
        + p("题|题目|式子|算式|加法|原题|减法题|数学题|算数题|题|题|算术题")
        + p(
            "中的|里面的|中|所用的|里的|用到的|的|用的|里面|用了哪|有哪|涉及哪|是哪|中出现了哪|含有哪|用的是哪"
        )
        + p("两个数|俩数|几个数|几个数字|两个数字|三个数|两个数值|俩数字|几个数值|两数|两项数字")
        + p("|||是什么|分别是多少|有哪些|能说说吗|还记得吗|你知道吗|是哪些|是多少|告诉我|列出来")
        + e,
        "operands",
    )
    yield (
        h
        + p(
            "之前|最开始|刚才|第一次|上一个|上个|在此之前|那前面|再往前面|上道题之前|换题以前|更早|上一道之前|你说的那道之前|前边|刚才那题前面|在它之前|再往前推|在换题之前|上一道题之前|上一道|换了这道题之前"
        )
        + p(
            "那道题|出过的题|那道数学题|那个算式|我问的题|那题我问的是啥|我说了什么式子|我让你算的哪道题|你记得是什么题吗|我给的题目|我问了哪道题|我问的是哪条算式|我最早提的算式|的那道题|那道题的算式|那题是什么|那道题目|那一题|那个式子|我问的是啥题|我问你的算式|那题的题目"
        )
        + e,
        "prior_task",
    )
    yield (
        h
        + p(
            "说说|能讲一下|能复盘一下|说一下|复习一下|重温一下|你讲下|列出|请复述一下|重复一下|帮我回忆下|告诉我|帮我列一下|对比一下|回顾一下|重新说说|回忆一下|说说看"
        )
        + p(
            "刚才|我之前|我出的|你刚听到的|刚刚你听到的|我给你布置的|我说的|我们聊的|刚才的|我之前出的|刚才说过的|我考你的|这|那|最后"
        )
        + p("两个算式|两个式子|两道题|两道数学题|两道题目|两题|两道算术题|俩算式")
        + e,
        "tasks",
    )
    for k, v in (("again", "一"), ("more_two", "两"), ("more_three", "三")):
        yield (
            h
            + p(
                "照刚刚那样|再接着|像刚刚一样|接着|跟刚才一样|给我|再给我|那就|还是一样|按原来的样子|再来，|之前那样|跟之前似的|用上次的方式|那就请你|能不能|麻烦|照旧|还是那个声音|再重复一遍，"
            )
            + p(
                "再来|再试|再学|继续来|接着叫|再叫|来|再做|再给我来|再学着叫|重复|再表演|再模仿|再叫唤|再吼"
            )
            + v
            + p("声|次|遍|回|下")
            + e,
            k,
        )
    yield (
        h
        + p("第一次|最先|头次|初次|第一回|一开始|最初|开头|最早|最开始|头一回|最前面|头一次")
        + p("你|你一共|你刚来时|你当时||你说你|你那会儿")
        + p(
            "叫的次数|学的次数|叫声的数量|模仿的次数|叫的声数|叫声次数|学叫了几下|学了几声|模仿了多少次|一共叫了几回|叫了多少声|叫了几下|学了几次|叫了多少次|叫了几遍"
        )
        + p("|||还记得吗|记得不|是多少|能想起来吗|有多少|还记得么|还有印象吗|知道吗|是什么")
        + e,
        "first_count",
    )
    yield (
        h
        + p(
            "刚才你|刚你|你刚刚|前面你|你前面|你之前|你上回|刚刚你|刚才你|你一共|你刚才|上一次你|你刚才那回|你上一回|你最近那回"
        )
        + p(
            "学的是哪个动物|模仿的是什么动物叫声|发出的声音是什么|模仿了什么动物|是学哪种动物叫声|学的是什么|模仿了什么声音|是模仿什么动物|学了什么声音|模仿的叫声是什么|是学的什么叫声|学哪种动物叫|学的是啥|学了啥动物的声音|模仿的是什么声音|学谁的声音|模仿谁叫|在学什么动物|模仿的啥声音"
        )
        + e,
        "heard",
    )


def run(seed=71135, steps=1450, n=2050):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or report.exists():
        raise FileExistsError(ck)
    old = config(PARENT)
    a, b, c, _ = data(old["seed"], old["draws"])
    if signature(a + b) != old["inputs"]:
        raise ValueError("parent drift")
    ban = {normalize(t) for t, *_ in [*probes(), *examples(), *all_examples(), *prompts(), *c]}
    ban.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    ban.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    rows = {}
    r = Random(seed)
    for i in range(n):
        for t, k in variants(r):
            h = normalize(t)
            if h in ban or not h or len(t) > LIMIT:
                continue
            if h in rows and rows[h][1] != k:
                rows.pop(h)
                ban.add(h)
                continue
            rows[h] = (t, k)
    add = []
    for t, k in rows.values():
        for s, m in ((0, 0), (1, 1), (r.randrange(2), r.randrange(2))):
            v = target(k, s, m)
            add.append((t, s, m, *[axis.index(key) for axis, key in zip(SCHEMA, v, strict=True)]))
    print(len(a), len(b), len(add), flush=True)
    test = pack(c)
    x, o, ctx, y = pack(a + b + add)
    pa, pb = len(a), len(a) + len(b)
    m = Episode.load(PARENT)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00043, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000023)
    start = monotonic()
    logs = []
    for step in range(1, steps + 1):
        m.train()
        i = torch.cat(
            [torch.randint(pa, (44,)), torch.randint(pa, pb, (20,)), torch.randint(pb, len(x), (50,))]
        )
        w = int(x[i].ne(0).sum(1).max())
        out = m(x[i, :w], o[i, :w], ctx[i])
        loss = sum(F.cross_entropy(z, t) for z, t in zip(out, y[i].T, strict=True))
        for z, t in zip(out, y[i].T, strict=True):
            top, idx = z.topk(2, dim=1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            loss = loss + 0.09 * (4.9 + alt - z.gather(1, t[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step in (1, 500, 1000, steps):
            row = dict(step=step, seconds=round(monotonic() - start, 2), **score(m, test))
            print(row, flush=True)
            logs.append(row)
    d = restore(PARENT)
    d.update(reader=m.state_dict())
    with ck.open("xb") as f:
        torch.save(d, f)
    actual = audit(Episode.load(NAME))
    Voice.load(NAME)
    print(actual["right"], actual["total"], set(r[0] for r in actual["errors"]), flush=True)
    result = dict(
        seed=seed,
        steps=steps,
        draws=n,
        sha256=digest(ck),
        parent=old["sha256"],
        history=logs,
        sources={**old["sources"], Path(__file__).name: digest(Path(__file__))},
        added=len(add),
        training=len(x),
        development=actual,
        inputs=signature(a + b + add),
        scope=old["scope"],
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
