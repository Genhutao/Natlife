"""Rehearse light and serious requests with social particles, directly and by report."""

import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .action_cue_fit import lessons
from .concept_train import ROOT
from .continual import digest
from .expression import LIMIT, encode
from .expression_ellipsis_fit import short
from .response_attitude import ACTS, Attitude
from .response_attitude_fit import sample
from .response_ellipsis_fit import VERSION as PARENT
from .response_scope_fit import examples

VERSION = "n1_response_attitude_tone"


def tones(r):
    def p(s):
        return r.choice(s.split("|"))

    x = p(
        "|||||||小猫|小可爱|你能|请|好啦，|小反派，|猫咪，|那你|好吧，|我觉得你可以|不如|能不能|可不可以|我想你|来|要不你|现在|先|你可以|我允许你|试试|让我们"
    )
    suffix = p(
        "||||呀|嘛|吧|哇|呀喵|呗|好不好|行不行|好嘛|喵|啦|哦|一点|可以嘛|些|一些|试试|点儿|哟"
    ) + p("|||。|！|?|？|～")
    play = p(
        "淘气点|俏皮一点|调皮些|任性一点|放松一些|尽管耍赖|撒个娇|撒娇|自由发挥|傲娇点|活泼一点|放肆一点|开个小玩笑|使个小性子|闹个小脾气|偶尔顶个嘴|耍个赖|耍赖|淘气|调皮|调皮一点|可爱点|小小地任性一回|傲娇一点|有点小脾气|当回淘气鬼|淘气一点|顽皮一些|俏皮点|故意逗我一下|跟我闹着玩|开玩笑"
    )
    serious = p(
        "认真|别胡闹|先别捣乱|不要淘气|别逗我|不要调皮|严肃|正经一些|认认真真一点|别耍小脾气|别闹了|别傲娇|别调皮|认真起来|别开玩笑了|不许胡闹|别玩了|给我认真点|态度认真点"
    )
    yield x + play + suffix, "play"
    yield x + serious + suffix, "serious"
    yield (
        p(
            "同学说|为什么要|他说|小猫说|她说|我朋友说|你以前很|不是让你|我没有要求你|我不是叫你|你昨天说过|他觉得小猫很|我以前也很|她为什么想|你觉得我会|我觉得他会|他不喜欢|复述：|你为什么会|你知不知道他喜欢"
        )
        + play
        + suffix,
        "unrelated",
    )
    yield (
        x
        + p(
            "想玩游戏|你想玩什么|喜欢我吗|喜欢什么游戏|好乖|和我玩个游戏|别不说话|你能说话吗|你在吗|你会说话吗|你想说什么|今天好开心|你真有趣|你觉得我有多大|讲个笑话|我叫可可|你是小猫|你是坏蛋|我要玩一局|我想玩游戏|你的名字叫什么|能和我玩吗|继续扮演|好好吃饭|咱们聊聊天|你好|你要做什么|你吃什么|你几岁|你不想理我吗|你算错了|你干嘛要算|你怎么这么聪明|你没听懂啊|哈哈|嘿嘿|我的问题是什么|你问我的是什么|你想问我的问题是什么|我为什么让你复述|你知道我是谁吗|我吃了啥|我说过什么|你是一只小猫"
        )
        + suffix,
        "unrelated",
    )
    yield (
        x
        + p(
            "你听懂了什么|你知道题意吗|你理解这题吗|说说我让你干啥|我问的是什么题|告诉我你理解了什么|你理解了什么|我刚刚让你干嘛|明白题意吗|你知道我想让你做什么吗|你明白了么|我说啥你听明白了吗"
        )
        + suffix,
        "interpret",
    )
    expr = str(r.randrange(200)) + p("+|加|乘以|×|减掉|除以|/|*|减去") + str(r.randrange(100))
    yield (
        expr
        + p("，| |。|")
        + p(
            "只理解就好|先说你听懂了什么|你觉得我问了什么|明白题意吗|把题意说出来|这题在问啥|只要理解|不用做，先讲讲我要求什么|我需要你做什么|只说算式|你明白我想干什么吗|你知道我在问什么吗|我只要你说说是什么运算|你只要理解题意|我想让你干什么|我问一下你听懂了没有|能读懂吗|看得懂吗"
        )
        + suffix,
        "describe",
    )
    yield (
        x
        + p(
            "你知道|算一算|给个答案|你算一下|那|计算||麻烦你，|赶快帮我算|给你一道题|考你一道题|那你知道|那你说|请问一下"
        )
        + expr
        + p(
            "是多少|等于多少|=几|结果多少|怎么算|有多大|怎么做|会算吗|答案多少|你会算吗|得几|计算结果|是几|能算吗"
        )
        + suffix,
        "plain",
    )


def run(seed=856775, steps=1100, *, name=VERSION, parent=PARENT, extra=None, rate=0.00084, sources=()):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    r = Random(seed)
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    rows = dict(sample(r) for _ in range(21000))
    for _ in range(810):
        for (s, _), (act, _, _) in lessons(r):
            if act in ("curious", "self", "tell", "guess", "meow", "known"):
                rows[s] = "unrelated"
    for _ in range(1350):
        rows.update(examples(r))
    for _ in range(7400):
        s, act, _, _ = short(r)
        rows[s] = "unrelated" if act == "other" else "plain"
    for _ in range(2900):
        rows.update(tones(r))
    if extra:
        rows.update(extra(r))
    data = [(s, k) for s, k in rows.items() if 0 < len(s) <= LIMIT]
    r.shuffle(data)
    test = data[:1536]
    train = sorted(data[1536:], key=lambda k: len(k[0]))
    x = encode([s for s, k in train])
    y = torch.tensor([ACTS.index(k) for s, k in train])
    v = encode([s for s, k in test])
    target = torch.tensor([ACTS.index(k) for s, k in test])
    m = Attitude.load(parent).train()
    opt = torch.optim.AdamW(m.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    stats = []
    for i in range(1, steps + 1):
        lo = r.randint(0, len(train) - 700)
        idx = lo + torch.randint(700, (80,))
        n = len(train[lo + 699][0])
        loss = F.cross_entropy(m(x[idx, :n]), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 275 == 0 or i == steps:
            with torch.no_grad():
                m.eval()
                pred = torch.cat([m(g) for g in v.split(256)]).argmax(-1)
                stats.append(int((pred == target).sum()))
                print(i, stats[-1], flush=True)
                m.train()
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=ACTS), f)
    report.write_text(
        json.dumps(
            dict(
                steps=steps,
                seed=seed,
                training=len(train),
                valid=len(test),
                correct=stats,
                params=sum(p.numel() for p in m.parameters()),
                sha256=digest(dst),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (parent + ".pt")),
                rate=rate,
                sources={n: digest(ROOT / n) for n in sources},
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
