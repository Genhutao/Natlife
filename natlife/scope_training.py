"""Train contrast pairs sharing the same affect word but different speaker and polarity."""

import json
import time
from random import Random

import torch
from torch.nn import functional as F

from .chronology import ACTIONS, Chronology
from .chronology_data import sample as mixed
from .concept_train import ROOT
from .continual import digest
from .echo_train import CLOCK, ITEMS, example
from .stance_training import AFFECT, KIN, ROLE, choose
from .timeline import batch_text


def pair(rng):
    pick = lambda s: choose(rng, s)
    feeling = pick(rng.choice(tuple(AFFECT.values())))
    subject = rng.choice(KIN + ROLE + ["你"])
    person = pick(
        "我|我自己|自己|我这会儿|本人|我之前|我刚才|我有些|我那天|自己有多|我现在|自己觉得|自己有点|当时我||"
    )
    when = pick("刚才|刚刚|从来|之前|根本|真的|明明|其实|可|也|又|真的|才|||||")
    denied = pick("没|没|没|没|没|并没|没有|从没|压根没有|并没有|绝没有|不曾|何曾|什么时候|几时|哪里")
    say = pick(
        "说|说|说|说|说过|讲|表示|表示过|承认|说了|跟你讲|说过什么|告诉过你|讲过|跟人说|说起|提过|跟你说|觉得"
    )
    prefix = pick("喂，|等一下|先等等，|你想想|哎|额|不对，|咳，|不过|嗯？|但是|哈哈，||||||||")
    suffix = pick("啊|哦|啦|嘛|吧|呢|呀|啊喂|的事|的|。|呀。|？|？|嘞|这事儿|哇|！||||")
    f = pick("很|太|特别|有些|那么|真的|有点|感觉|十分||||||") + feeling
    r = rng.random()
    deny = f"我{when}{denied}{say}"
    if r < 0.57:
        x = rng.choice(
            [
                f"{deny}{person}{f}",
                f"我{denied}说自己{f}",
                f"我{when}{denied}说自己{feeling}",
                f"我{when}{denied}{say}{person}{feeling}",
                f"我哪里{f}了",
                f"有谁说我{f}了吗",
                f"我才不是{feeling}呢",
                f"别把我说得那么{feeling}",
                f"说什么呢，我又没有{feeling}",
                f"我{denied}说过自己{f}",
            ]
        )
        y = rng.choice(
            [
                f"{subject}{when}{denied}{say}自己{f}",
                f"{deny}{subject}{f}",
                f"我{when}说过{person}{f}",
                f"我{when}{denied}说自己叫小雨",
                f"我{when}说自己{f}",
                f"我说的是{subject}{f}",
                "没说你要走",
                f"我{denied}让你回来",
                f"我知道你{f}",
            ]
        )
        a, b = "retract", "plain"
    elif r < 0.79:
        a = rng.choice(tuple(CLOCK))
        period = pick(CLOCK[a])
        item = pick(ITEMS)
        x = rng.choice(
            [
                f"{period}我{item}怎样",
                f"我{period}啥{item}",
                f"{period}我的{item}咋样",
                f"{period}我什么{item}",
                f"我{period}是什么{item}",
                f"你说我{period}是啥{item}",
                f"{period}我{item}好不好",
                f"记得我{period}的{item}么",
                f"还想得起来我{period}的{item}吗",
            ]
        )
        y = rng.choice(
            [
                f"现在我{f}",
                f"{period}{subject}啥{item}",
                f"你能理解我的{item}吗",
                "我心情还可以",
                "我的心情挺好的",
                "我现在心情差得要命",
                "你真的懂我的心情吗",
            ]
        )
        b = "plain"
    else:
        x = pick(
            "你是什么身份|那你又是谁|我怎么称呼你|方便再说一下你是谁吗|我叫什么名字|你还能叫出我的名字吗|你扮演的角色叫什么|在戏里你叫什么|你喊我什么|我该喊你什么|怎么称呼我才合适|你觉得你是谁|你现在叫什么|你记得我叫什么吗|怎么称呼你|你还记得咱俩的名字吗|请叫我阿岚|你知道我的名字吗|只说出你的名字就行|喊一遍我的名字|你给自己起个名字吧"
        )
        y = pick(
            "书是谁的|他的耳机借给谁了|刚才存的东西叫什么|之前那件东西是谁带来的|他跟那位朋友怎么认识的|这个东西是我给你的吗|谁跟我们一块儿去的|你还记得钥匙是交给谁的吗|我让谁来接你|他带了什么|那盘磁带谁录的|你能想起来那本书的名字吗"
        )
        a, b = "address", "lookup"
    return ((prefix + x + suffix, a), (prefix + y + suffix, b))


def sample(rng):
    if rng.random() < 0.33:
        return pair(rng)
    if rng.random() < 0.23:
        return example(rng), example(rng)
    return mixed(rng), mixed(rng)


def train(steps=7800):
    seed = 7733311
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = Random(seed)
    net = Chronology.load().train()
    target = ROOT / "adapters/n1_scope.pt"
    opt = torch.optim.AdamW(net.parameters(), lr=0.000225, weight_decay=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=32,
        parent=digest(ROOT / "adapters/n1_chronology.pt"),
        source=digest(ROOT / "scope_training.py"),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        pairs = [row for _ in range(16) for row in sample(rng)]
        ids, lengths = batch_text([x for x, _ in pairs])
        if int(lengths.max()) > 96:
            raise ValueError("long input")
        y = torch.tensor([ACTIONS.index(v) for _, v in pairs])
        ids.masked_fill_((ids >= 8) & (torch.rand(ids.shape) < 0.014), 3)
        _, p, _, _, aux = net(ids, lengths)
        loss = F.cross_entropy(p, y, label_smoothing=0.012) + 0.002 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.4, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 400 == 0 or i in (1, steps):
            row = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                hits=int((p.argmax(-1) == y).sum()),
                loss=round(float(loss.detach()), 5),
            )
            stats["log"].append(row)
            print(row, flush=True)
    torch.save(dict(model=net.state_dict(), queries=ACTIONS), target)
    stats["sha256"] = digest(target)
    (ROOT / "results/train_n1_scope.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
