"""Robustness fine-tune with novel referents, cross-category decoys and contrastive scope."""

import json
import random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .occasion_hint import GROUPS, MODES, NAME, TARGETS, HintReader
from .occasion_hint_fit import batches, form
from .occasion_lessons import draw, pick
from .reverie import LIMIT, encode

VERSION = NAME + "_scope"


def transfer(r):
    def p(s):
        return pick(r, s)

    k = r.randint(1, len(GROUPS) - 1)
    broad = r.random() < 0.49
    value, s = form(r, k, broad)
    time = p(
        "|||之前|那时|昨天|刚才|今天|前天|今早|昨儿个|你记得我|中午|那一次|那时候|两天前|下午|今晚|昨天早上|上回|早上"
    )
    where = (
        p("在|在|去|在|到")
        + "".join(chr(r.randrange(0x4E00, 0x9F00)) for _ in range(r.randint(1, 3)))
        + p("巷|村|湖边|街|小路|苑|路|山|洲|店|港|茶馆|小区|桥|市|里|广场|城|河畔|林|镇|公园")
    )
    peer = p("跟|和|同") + draw(r, "person") + p("|||一起|一块儿")
    end = p("||。|！|呀|啊|呢|啦|吧|了|喵")
    pre = r.choice((time + "我", "我" + time))
    if r.random() < 0.35:
        other = p("他|你|她|老头|奶奶|朋友|小敏|别人|小王|外婆")
        no = p(
            "我明天|我明晚|我下周|我不爱|我不想|我不喜欢|建议我|听说他|我没|推荐我|我平时|我经常|我喜欢|我想要|我想去|我通常|我准备|如果我|我该|你想|我想|我打算|你要|她想|你爱|我不记得你|他喜欢|我觉得她"
        )
        obj = p(
            "放学 写字 下棋 上班 钓鱼 看热闹 喝牛奶 看比赛 考试 吃饭 听广播 见面 挂面馆 跑到对面 和面 煮面 唱戏 听戏 听报告 听故事 听演唱会 听节目 听不见 低头 唱片 开会 买面包 吐司店 茶馆 喝可乐 购物 喝酸奶 喝豆浆 喝酒 巧克力 喝水 打工 音乐会 喝粥 买咖啡 咖啡店 吃面包糠 包饺子 包包子 买奶茶 听相声 吃鸡 散会 打电话 打鼓 看表演 逛街 看比赛 听不懂 买书 买菜 吃东西 买水果 写书 书店 买电影票 去电影院 喝汽水 面粉 饭店 面馆 肉丸 赶车 烧烤 鸡蛋 方便 酸奶 蛋羹 面团 咖啡馆 奶油 面具 面条店 炸鸡 烧卖 蛋炒粉 牛肉 烧肉 见面 聚会 看海 玩耍 汤圆 小心 点心 打开电脑 开玩笑 鱼丸".replace(
                " ", "|"
            )
        )
        bare = s.replace("<", "").replace(">", "")
        question = p("去哪儿|跟谁|和谁|在哪里|同谁|哪里|在哪|去什么地方")
        return (
            r.choice(
                (
                    no + question + bare + end,
                    other + time + question + bare + end,
                    "我" + question + obj + end,
                    obj,
                    pre + where + obj + end,
                    other + question + bare + "的？",
                    "我在谁家" + bare + "？",
                    "你知道" + other + question + bare + "吗",
                )
            ),
            "pass",
            0,
            "none",
        )
    if r.random() < 0.72:
        return pre + r.choice((where, peer + where, where + peer, peer)) + s + end, "record", k, "none"
    target = r.choice(("person", "place"))
    ask = (
        p("跟谁|和谁|跟谁一起|和哪位|同谁|跟哪个人|和谁一块儿|跟什么人") + r.choice(("", where))
        if target == "person"
        else r.choice(("", peer)) + p("去哪里|在何处|在哪儿|在什么位置|去什么地方|在哪里|去哪|在哪")
    )
    return pre + ask + s + end + p("|？|?"), "general" if broad else "specific", k, target


def dataset(r, n):
    rows = {}
    for _ in range(n):
        tagged, m, k, t = transfer(r)
        mask = []
        keep = False
        text = ""
        for c in tagged:
            if c in "<>":
                keep = c == "<"
            else:
                text += c
                mask.append(int(keep))
        if len(text) <= LIMIT:
            rows[text] = ((MODES.index(m), k, TARGETS.index(t)), mask + [-100] * (LIMIT - len(text)))
    x = list(rows)
    r.shuffle(x)
    return encode(x), torch.tensor([rows[s][0] for s in x]), torch.tensor([rows[s][1] for s in x])


def train(seed=319156, steps=2200):
    path = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    X = dataset(random.Random(seed), 83000)
    Y = batches(seed + 5, 73000)
    x, y, z = [torch.cat((a, b)) for a, b in zip(X, Y, strict=True)]
    validation = 4096
    unobserved = torch.ones(len(x), dtype=torch.bool)
    unobserved[:validation] = False
    # Do not train on an input present in either segment of the held-out split.
    hashes = {row.numpy().tobytes() for row in x[:validation]}
    for i in range(validation, len(x)):
        if x[i].numpy().tobytes() in hashes:
            unobserved[i] = False
    train_ids = unobserved.nonzero().flatten()
    net = HintReader.load().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00165)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    log = []
    for i in range(1, steps + 1):
        idx = train_ids[torch.randint(len(train_ids), (96,))]
        *outputs, tags = net(x[idx])
        loss = sum(F.cross_entropy(q, y[idx, j]) for j, q in enumerate(outputs)) + 4.0 * F.cross_entropy(
            tags, z[idx]
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if i % 400 == 0 or i == steps:
            with torch.inference_mode():
                batch = [net.eval()(v) for v in x[:validation].split(256)]
                *p, ta = [torch.cat(q) for q in zip(*batch, strict=True)]
                right = torch.stack(
                    [q.argmax(1).eq(y[:validation, j]) for j, q in enumerate(p)]
                    + [(ta.argmax(1).eq(z[:validation]) | z[:validation].eq(-100)).all(1)],
                    1,
                )
                log.append(dict(step=i, hits=right.sum(0).tolist(), joint=int(right.all(1).sum())))
                print(log[-1], flush=True)
                net.train()
    with path.open("xb") as dst:
        torch.save(dict(model=net.state_dict(), schema=(MODES, GROUPS, TARGETS)), dst)
    info = dict(
        seed=seed,
        rows=len(train_ids),
        validation=validation,
        stats=log,
        sha256=digest(path),
        source=digest(ROOT / "occasion_hint_scope.py"),
        parent=digest(ROOT / "adapters" / (NAME + ".pt")),
    )
    report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
