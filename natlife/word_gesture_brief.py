"""Short utterances have less redundancy. Preserve participant contrast there too."""

import json
from random import Random

import torch
from torch.nn import functional as F

from .word_gesture_course import VARIATIONS
from .word_gesture_fit import (
    CONDITIONS,
    LIMIT,
    ROOT,
    SCHEMA,
    SOCIAL_DEV,
    TASK_DEV,
    Gesture,
    acts,
    all_examples,
    config,
    develop,
    digest,
    examples,
    exchange_held,
    held,
    label,
    normalize,
    pack,
    probes,
    prompts,
    signature,
)
from .word_gesture_refine import NAME as PARENT
from .word_gesture_refine import table

NAME = "n1_word_gesture_v3"


def short(r):
    p = lambda x: r.choice(x.split("|"))
    h = p(
        "|||||那|现在|这次|哎|小猫|换个方向，|嗯|来，|好，|轮到|嗯，|哈哈，|接着|你看|这回|这下|嗯哼|那就|欸|好啦|下一次|那么|嗯嗯|然后|要不"
    )
    e = p(
        "|||||啦|了|了吧|了啊|呢|嘛|呀|吧|好不好|试试|吧喵|啊|呀喵|哦|行吗|好嘛|可以吗|喽|吧！|下|一下下"
    )
    for person, k in (("我", "user"), ("你", "actor")):
        yield (
            h
            + person
            + p(
                "来|来|来|来吧|来试试|也来|也来一下|先来|来一次|来一回|主动|试试|上|来做|再来一次|接着来|做|来一遍|上场|也试试|继续|来一把|来一个"
            )
            + e,
            "turn_" + k,
        )
        yield (
            h
            + p("该|换|轮到|该轮到|让|交给|轮|换成|这次换|该换|换到|该由|下面轮到|轮着|这回换")
            + person
            + p("|||来|自己来|主动|试试看|动手|来吧|来做|来啦|来了|了|说了算|再来")
            + e,
            "turn_" + k,
        )
    for kind, (v, past) in VARIATIONS.items():
        yield (
            h
            + p(
                "不要|不用|别|先别|别再|不用再|不要再|不许|停止|先不|不可以|请别|别一直|不想再|别老|先不要再|不需要再|不准"
            )
            + r.choice([p(v), p(past).replace("了", "").replace("过", "").replace("的", "")])
            + p("|我|我了|了|啦|了嘛|了|了啊|了呀|了吧|我啦|下去|下去了")
            + e,
            "stop",
        )
        yield (
            h
            + p(
                "你会|你要|你打算|你可以|会|能不能|可以|请|小猫会|你能|猫猫能|你想要|你想怎么做，|想听你|想看你|你准备|你愿意|你来|那你能|你还会"
            )
            + p("怎么|怎样|如何|来|怎么来|试着|好好|再|再来|也来|轻轻|")
            + p(v)
            + "我"
            + e,
            "actor_" + kind,
        )
        yield (
            h
            + p(
                "那为什么|别问|她说|我听到|她说过|如果|我没说过|这句话是|重复这句：|你敢说|她想|你猜|我没说|我只是说|我没说要|他说|她让我|他帮我"
            )
            + p("我来|你来|我会|你会|你也|换我|换你|你先来|我先来|别|不许|不要|别再|你喜欢")
            + p(v)
            + p("我|她|你|小猫|自己|嘛|了")
            + e,
            "none",
        )
    yield (
        h
        + p(
            "我来看看|我来啦|我来了|你来过吗|我来找你|我来看你了|我来了喔|你来过没|你来这干嘛|换个主题|换你问|你先说句话|你来出题|我来问|我来听听|你来回答|我要来考考你|我先走|换了|换我说|你来复述|你来吧，学我说|换你说|换你讲|你试着学学我|先别说|不用停|我也来了|我来这儿|你来我家|你来做什么|你来帮我算|你能算吗|你想说什么|我也喜欢|我来陪你|我不来了|别停|我爱你|来玩|等我回来|你什么时候来|没来|回来|我回来了|好吧|你自己|想你|你还爱我吗|再来一次"
        )
        + e,
        "none",
    )


def train(seed=36421, steps=715):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    src = ROOT / "adapters" / (PARENT + ".pt")
    if cfg["sha256"] != digest(src):
        raise RuntimeError("parent drift")
    net = Gesture.load(PARENT).net
    groups = table(seed)
    r = Random(seed)
    exclude = {
        normalize(t)
        for t, *_ in [
            *held(),
            *acts(),
            *examples(),
            *all_examples(),
            *probes(),
            *prompts(),
            *exchange_held(),
        ]
    }
    exclude.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    pairs = {}
    for _ in range(1890):
        for text, key in short(r):
            h = normalize(text)
            if not h or h in exclude or len(text) > LIMIT:
                continue
            if h in pairs and pairs[h][1] != key:
                exclude.add(h)
                pairs.pop(h)
                continue
            pairs[h] = text, key
    for t, k in pairs.values():
        for i in sorted({r.randrange(1, len(CONDITIONS)), r.randrange(len(CONDITIONS)), 1}):
            y = label(k, CONDITIONS[i])
            groups["compact"].append((t, i, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)]))
    rows = []
    regions = []
    for k, n in dict(none=28, act=25, read=12, stop=10, switch=14, compact=44).items():
        region = groups[k]
        regions.append((len(rows), len(rows) + len(region), n))
        rows.extend(region)
    x, o, c, y = pack(rows)
    print(len(rows), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.000332)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000031)
    net.train()
    for step in range(1, steps + 1):
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in regions])
        w = int(x[j].ne(0).sum(1).max())
        outs = net(x[j, :w], o[j, :w], c[j])
        loss = sum(F.cross_entropy(v, t) for v, t in zip(outs, y[j].T, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
    data = torch.load(src, map_location="cpu", weights_only=True)
    data["net"] = net.eval().state_dict()
    with ck.open("xb") as f:
        torch.save(data, f)
    result = develop(Gesture.load(NAME).net)
    print(result["right"], result["n"], result["failed"], flush=True)
    report = dict(
        seed=seed,
        steps=steps,
        training=len(rows),
        counts={k: len(v) for k, v in groups.items()},
        params=cfg["params"],
        voice=cfg["voice"],
        sha256=digest(ck),
        parent=cfg["sha256"],
        inputs=signature(rows),
        sources={**cfg["sources"], "word_gesture_brief.py": digest(ROOT / "word_gesture_brief.py")},
        development=result,
        scope="Abbreviated switches, stop and counterexamples. Known v1 development set; directions repeated in different contexts, not independent.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
