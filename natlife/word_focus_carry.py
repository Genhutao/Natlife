"""Retain a numeric argument independently of whether its referent is available.

Replay the *same* pairs with corrected count targets. Add contrast on pronouns,
corrections and embedded verb phrases. The first model remains a control.
"""

import json
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .neural_dialogue import restore
from .word_focus_course import draw
from .word_focus_fit import (
    INTENTS,
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    Focus,
    Speech,
    all_examples,
    check,
    config,
    data,
    digest,
    evaluate,
    examples,
    moments,
    normalize,
    pack,
    prompts,
    signature,
    sounds,
)
from .word_focus_fit import NAME as PARENT
from .word_scope_fit import BEFORE
from .word_scope_fit import dataset as original

NAME = "n1_word_carry"


def augment(r):
    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "|||||那个，|告诉你，|有件事，|关于我，|如果问到我，|换我介绍自己了，|你说我呀，|你问我的话，|轮到我啦，|至于我自己嘛，|提起我本人，|咱俩还没认识吧，|你记一下啊，|你搞错了吧，|不行，|我的话，|你看啊，|说起我自己呢，|那我呢，|我先自我介绍一下，|那个，|你还记得吗，|你看，|所以呢，|你听清楚，|我好奇的是|我想了解下|我想打听打听|能不能给我说一说|请问|可不可以告诉我|有点好奇|我想知道|我特别想问"
    )
    end = p("||||||呀|呀？|的|呢|啊|啦|么|吗|嘛|吧|呢？|来着|呗|嘛？|？|。|！|啊？|？")
    orig = list(draw(r))
    for i in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13):
        t, k, w, c = orig[i]
        if i in (0, 1, 2, 3, 4):
            yield lead + t, k, w, c
    w = orig[0][2]
    yield (
        lead
        + p(
            "我叫|我叫|我的名字是|请叫我|我是说我叫|我其实叫|你可以叫我|喊我|我的真名叫|我真实的名字是|大家叫我|我叫做"
        )
        + w
        + p("|||||。|吧|哦|！|，多关照|，请记着"),
        "my_name",
        w,
        "none",
    )
    yield (
        lead
        + p(
            "我的名字才不叫|我小名才不是|我的名字根本就不是|我哪是叫|请别再喊我|不许再叫我|我不叫|以后不要管我叫|我才不是叫|我真不是叫|我名字可不是|我的名字就不是|我可不叫|我的名字才不是叫"
        )
        + w
        + end,
        "reject_label",
        w,
        "none",
    )
    yield (
        lead
        + p(
            "我可从没说过我叫|我并没有叫你叫我|我没说自己叫|我没有说我的名字是|我可从没让你喊我|我又没有要你叫我|我可没有要你喊我|我没让你管我叫|我并没有让你叫我|你听错了，我没说过我叫|我没说我叫"
        )
        + w
        + end,
        "deny_label",
        w,
        "none",
    )
    yield (
        lead
        + p("你叫我|谁叫我|你喊我|你管我叫|刚刚喊我")
        + w
        + p("做什么|干吗啊|有什么原因吗|是为啥|是为什么|什么原因|干什么呀|为啥呢|啥意思|做啥|啥情况")
        + end,
        "peer_origin",
        "",
        "none",
    )
    yield (
        lead
        + p("你|你自己|这个|N1的|你用的|你这个|你的|你这|你那个|你取的")
        + p("名字|名|代号|昵称|称呼|名儿|模型名|称号")
        + p(
            "的来头|的起源|究竟是咋来的|有什么缘故|由来|的来源|的由来|的缘由|有什么寓意|的故事|是咋想的|是哪儿来的|是为什么取的|有什么来头|出自哪里|怎么选的|是啥意思|什么含义|是从哪儿来的|的意义|有什么讲究"
        )
        + end,
        "origin",
        "",
        "none",
    )
    yield (
        lead
        + p(
            "我|我这个|我的|我那|她|小猫|猫|我家的狗|我外公|我自己|那个小姑娘|我同桌|我同事|他们|隔壁的人|我朋友|小鹿|你朋友|她的|我这"
        )
        + p(
            "名字有什么意思|的名字是怎么来的|为什么叫这个名字|为啥会叫这个|名字的由来|为什么也叫这个|名字有什么含义|为什么会被叫做这个|名字有什么讲究|的名字代表什么|名儿有什么来历|这名怎么写|名字怎么取的|名字有含义吗|怎么会叫这个名字"
        )
        + end,
        "pass",
        "",
        "none",
    )
    yield (
        lead
        + p("叫我|叫我|叫我|喊我|叫我|你叫我|她叫我|我叫你|你为什么叫我|为什么喊我|是你叫我|干嘛叫我")
        + p(
            "做饭|上班|睡觉|做事|洗碗|跑步|去拿东西|带个东西|出门|帮个忙|来帮忙|过去|快起床|回家|写作业|帮忙|过来|干活|给钱|来|起床|打球|起来|出去|吃饭|等你|加班|换个方式|别走|干嘛|等等|安静|去学习|闭嘴|做什么|干吗|起立|早点睡|去睡觉|别理她|别说话|去帮他|帮帮你|吃饭|打工|算算看"
        )
        + end,
        "pass",
        "",
        "none",
    )
    yield (
        lead
        + p(
            "前面|我之前|我刚才的|那|我刚刚问的|刚才那|我前后说的|刚提的|我上一条和上上一条|先后那|刚刚那|我这|这"
        )
        + p("两问|两句话|两句|两个问题|两条消息|两次提问|两句问话")
        + p(
            "的关系|的意思有差别吗|有何不同|意思一样吗|有什么关系|是不是在讲一个事|的联系|意思相同吗|的关联|怎么联系起来|有什么关联|有啥共同之处|区别在哪里|意思有区别吗|是同一件事吗|什么联系|是在说一件事吧"
        )
        + end,
        "relate",
        "",
        "none",
    )
    z = r.choice(
        [
            ("一声", "once"),
            ("两声", "twice"),
            ("三声", "thrice"),
            ("两下", "twice"),
            ("一下", "once"),
            ("叫看", "once"),
            ("叫", "once"),
        ]
    )
    yield (
        p(
            "||你|你先|你来|你也|你也先|让我听听你|试着|那就|学着|你学着|我想听你|你就|你能不能|能不能请你|那你|好呀，|我听你|让我听你"
        )
        + "叫"
        + z[0]
        + p("|呀|呗|给我听|我听听|给我听听|听听|试试|看看|听一下|试一试|嘛|吧|好不好|让我听听")
        + end,
        "call",
        "",
        z[1],
    )


def run(seed=417083, steps=1700, draws=3400):
    from .word_focus import COUNTS

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    before = config(PARENT)
    old, base, more, val, overlap = data(before["seed"], before["draws"])
    _, _, splits, _ = original(old["seed"], old["draws"], config(BEFORE))
    if signature(base + more) != before["inputs"]:
        raise ValueError("changed examples")
    blocked = {normalize(t) for t, *_ in [*prompts(), *examples(), *all_examples(), *val]}
    blocked.update(normalize(t) for g in splits for t, *_ in g)
    blocked.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    blocked.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))

    def fix(rows):
        counts = {t: c for t, ctx, a, c, *_ in rows if INTENTS[a] == "call"}
        return [
            (t, ctx, a, counts.get(t, c) if INTENTS[a] == "ask_sound" else c, l, e)
            for t, ctx, a, c, l, e in rows
        ]

    more = fix(more)
    val = fix(val)
    add = []
    r = Random(seed)
    observed = {}
    for _ in range(draws):
        for t, k, v, cnt in augment(r):
            if normalize(t) in blocked or v and t.count(v) != 1:
                continue
            if len(t) > 90:
                continue
            if t in observed and observed[t] != (k, v, cnt):
                raise ValueError(t)
            observed[t] = k, v, cnt
    for t, (k, v, cnt) in observed.items():
        l = t.index(v) if v else -100
        for ctx in [0, 1] if k == "call" else [r.randrange(2)]:
            y = "ask_sound" if k == "call" and not ctx else k
            add.append((t, ctx, INTENTS.index(y), COUNTS.index(cnt), l, l + len(v) - 1 if v else -100))
    print(len(base), len(more), len(add), flush=True)
    m = Focus.load(PARENT)
    # The link, voice and schema are held fixed.
    m.link.requires_grad_(False)
    opt = torch.optim.AdamW(
        (p for p in m.parameters() if p.requires_grad), lr=0.00038, weight_decay=0.008
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000026)
    test = pack(val)
    x, o, c, y = pack(base + more + add)

    def measure(step):
        return dict(step=step, **evaluate(m, test))

    logs = [measure(0)]
    start = monotonic()
    a, b = len(base), len(base) + len(more)
    for step in range(1, steps + 1):
        m.train()
        i = torch.cat(
            [torch.randint(a, (40,)), torch.randint(a, b, (32,)), torch.randint(b, len(x), (34,))]
        )
        n = int(x[i].ne(0).sum(1).max())
        out = m(x[i, :n], o[i, :n], c[i])
        loss = sum(
            F.cross_entropy(z, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for z, t in zip(out, y[i].T, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 500 == 0:
            row = measure(step)
            logs.append(row)
            print(row, flush=True)
    d = restore(PARENT)
    d.update(model=m.state_dict())
    with target.open("xb") as f:
        torch.save(d, f)
    m = Focus.load(NAME)
    Speech.load(NAME)
    results = {
        k: check(m, g, e)
        for k, g, e in (
            ("development", prompts(), overlap),
            ("earlier", examples(), set()),
            ("prior_dev", all_examples(), set()),
        )
    }
    for s in results.values():
        print(s["right"], s["rows"], s["errors"][:4], flush=True)
    record = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        inputs=signature(base + more + add),
        extra=len(add),
        replay=b,
        seconds=round(monotonic() - start, 2),
        history=logs,
        parent=before["sha256"],
        sha256=digest(target),
        sources={**before["sources"], Path(__file__).name: digest(Path(__file__))},
        scope="Count available regardless of the presence of a sound. New combinations supplement corrected supervision. Prior controls use their original labels, including pass for denial.",
        **results,
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
