"""Test vocabulary substitution rather than memorizing the list of foods."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .word_inquiry import ACCESS, LIMIT, PARENT, Inquiry, shared, vector
from .word_inquiry import NAME as PREVIOUS
from .word_inquiry_fit import (
    ROOT,
    config,
    data,
    digest,
    evaluate,
    normalize,
    pack,
    signature,
    write_report,
)
from .word_sharing import Sharing

NAME = PREVIOUS + "_transfer"


def new_test():
    for noun in (
        "松茸",
        "椰蓉紫薯包",
        "枸杞",
        "山楂糕",
        "铁板香菇",
        "李子",
        "榴莲",
        "糖炒栗子",
        "秋葵",
        "银耳羹",
    ):
        for speaker, kind in (("我", "guest"), ("你", "host"), ("小猫", "animal")):
            for phrase in (
                f"{speaker}能吃{noun}吗",
                f"{speaker}现在可以吃{noun}么",
                f"{noun}{speaker}也能吃吗",
                f"那{speaker}吃{noun}行不行呀",
            ):
                yield phrase, "food_" + kind, noun
        for s in (
            "今天我吃了",
            "我本来就不想吃",
            "我爸问我能不能吃",
            "你不想分我一点",
            "你爱吃",
            "我超想吃",
            "我也想吃",
            "她可以吃",
            "你喜欢吃的是",
        ):
            yield s + noun, "other", ""
    for person, kind in (("我", "guest"), ("你", "host")):
        for x in (
            "刚刚@说了句什么",
            "刚才@讲的是哪句话",
            "@上句话的原文是啥呀",
            "@方才讲什么来着",
            "@刚才那句话怎么说的呀",
            "上条@说啥了啊",
        ):
            yield x.replace("@", person), "speech_" + kind, ""


def extra(r):
    def p(s):
        return r.choice(s.split("|"))

    head = p(
        "|||||||||那|所以|请问|那么|宝贝，|我特别想知道|我有点没听清，|等会儿|那请问|哎|那到底|我想问一下"
    )
    tail = p("|||||||？|啊|呀|来着|嘛|呢|吗|诶|的|啦")
    # Invented nouns, common roots and arbitrary unseen CJK units.
    roots = "金奶蓝花柠椒雪壳蛋羊梅青番鲈牛泥柚南雪梨山紫冰蒸夏菜荞麦玉米酥巧菠菜西瓜粉芋煎沙冰烧籽酱菠萝肉奶糖椒米茉莉苹果腐萝卜龙须糕文鱼桂荔豆饼桃荷香糕子山竹克牛冷薄可力膏"

    def invent():
        return "".join(
            r.choice(roots) if r.random() < 0.67 else chr(r.randrange(0x5000, 0x9E00))
            for _ in range(r.choice([1, 2, 2, 2, 3, 3, 4, 4, 5, 6, 7, 9]))
        )

    for who, k in (
        ("我", "guest"),
        ("你", "host"),
        (p("猫咪|小猫|猫|小狗|我家狗|小猫咪|小奶猫|狗狗|奶狗|狗"), "animal"),
    ):
        item = invent()
        ph = who + p("||||||也|也|刚刚|现在|此时|平时|还")
        pred = p(
            "能吃|能吃|能吃|能不能吃|能不能吃|可以吃|可以吃|可不可以吃|适合吃|可以尝|能尝|适不适合吃|能吃点"
        )
        end = p("||吗|嘛|吗|吗|么|不|吗|行吗|吗|可以吗|好不好|不行吗")
        for t in (
            ph + pred + item + end,
            item + ph + pred + end,
            ph + "吃" + item + p("行吗|好吗|可以吗|合适吗|好不好|行不|好么|合适不|行不行|可不可以|行么"),
        ):
            if t.count(item) == 1:
                yield head + t + tail, "food_" + k, item
        yield (
            head
            + ph
            + p(
                "要吃|吃过|吃了|就想吃|想吃|喜欢吃|爱吃|不能吃|第一次吃|必须吃|可以做|敢吃|不可以吃|不想吃|爱不爱吃|能煮|能喝|想不想吃|帮我吃|可以拿|为什么吃"
            )
            + item
            + p("||吗|不|行吗|嘛")
            + tail,
            "other",
            "",
        )
        yield (
            head
            + p(
                "我姐问|老师问|别人问|我问的是|昨天说|不是问|她刚才问|我没有问|他想知道|他昨天说|别再问|我才不管|我知道|我明白|他不清楚|我不关心|我刚回答了|请重复：|朗读："
            )
            + ph
            + pred
            + item
            + end
            + tail,
            "report",
            "",
        )
        yield (
            head
            + p("他|她|我妈|小王|别人|他弟弟|姐姐|他朋友|我哥|我妹|我爸爸|同学|老师|爷爷")
            + pred
            + item
            + end
            + tail,
            "other",
            "",
        )
        yield (
            head
            + ph
            + pred
            + p(
                "我的吗|你的|几口|一点吗|一个吗|这份|这些吗|哪种|一口吗|什么东西|这么多吗|什么|这个吗|点吗|啥|什么呢|东西吗|东西|完吗|一点点吗|多少|吗|不|点什么呢|一些吗|了吗|吃看吗|几块"
            )
            + tail,
            "other",
            "",
        )
    for who, other, k in (("你", "我", "host"), ("我", "你", "guest")):
        ago = p("刚刚|刚才|上句|上条|上一句|方才|刚|刚才那句")
        subj = r.choice([who + ago, ago + who])
        v = p(
            "怎么回|是怎么回|怎么答|是怎么答|怎么回答|怎么回复|是怎么回复|怎样答|如何回复|咋回|是咋回复|怎么回应"
        )
        w = p("回了|答了|告诉了|发了|回复了|回答了|问了|给")
        yield head + subj + v + other + p("的|的|的来着|的啊|的呀|的呢|") + tail, "speech_" + k, ""
        yield (
            head
            + subj
            + w
            + other
            + p("什么|什么话|啥|哪句话|的什么|什么内容|哪句|什么东西|了什么|啥呀")
            + tail,
            "speech_" + k,
            "",
        )
        yield (
            head
            + subj
            + p("为什么|为什么要|怎么又|为啥|是想|是不是想|能不能|有什么理由|是不是应该")
            + p("回|说|答|问|对")
            + other
            + p("什么|什么话|啥|的话|这些|这句话|那件事|是谁|这个问题|")
            + tail,
            "other",
            "",
        )


def run(seed=255713, steps=1920, draws=2250):
    dest = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    cfg = config(PREVIOUS)
    old, tests, _ = data(cfg["seed"], cfg["draws"])
    if signature(old) != cfg["inputs"] or config(PARENT)["sha256"] != cfg["parent"]:
        raise ValueError("parent changed")
    base = Sharing.load(PARENT).reader.requires_grad_(False).eval()
    origin = Inquiry.load(PREVIOUS)
    net = origin.net.train()
    seen = {normalize(t) for t, k, v in old}
    held = [t for t in new_test() if normalize(t[0]) not in seen]
    tests["substitution"] = held
    blocked = {normalize(t) for rows in tests.values() for t, k, v in rows} | seen
    r = Random(seed)
    ext = {}
    for i in range(draws):
        for row in extra(r):
            t, k, v = row
            key = normalize(t)
            if key not in blocked and len(t) <= LIMIT:
                ext[key] = row
    print(len(old), len(ext), Counter(x[1] for x in ext.values()), flush=True)
    training = old + list(ext.values())
    ids, order, table, y, span = pack(training)
    choices = list(product(*ACCESS))
    state = vector(choices, ACCESS)
    pools = defaultdict(list)
    for j, (_, k, _) in enumerate(training):
        pools[(j >= len(old), k)].append(j)
    groups = [
        (torch.tensor(v), 34 if k == "other" else 10 if k == "report" else 7)
        for (_, k), v in pools.items()
    ]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00084, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    trace = []
    for step in range(1, steps + 1):
        b = torch.cat([v[torch.randint(len(v), (count,))] for v, count in groups])
        w = int(ids[b].ne(0).sum(1).max())
        cond = torch.randint(len(choices), (len(b),))
        z = net(*shared(base, ids[b, :w], order[b, :w]), state[cond])
        labels = torch.cat((table[y[b], cond], span[b]), 1)
        loss = sum(
            a * F.cross_entropy(q, t)
            for q, t, a in zip(z, labels.T, (1.0, 0.85, 0.65, 0.33, 0.76, 0.65, 0.65), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 400 == 0:
            trace.append([step, round(float(loss.detach()), 6)])
            print(trace[-1], flush=True)
    results = {k: evaluate(base, net, v) for k, v in tests.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    payload = torch.load(ROOT / "adapters" / (PREVIOUS + ".pt"), map_location="cpu", weights_only=True)
    with dest.open("xb") as f:
        torch.save({**payload, "reader": net.state_dict()}, f)
    write_report(
        report,
        dict(
            seed=seed,
            steps=steps,
            draws=draws,
            parent=cfg["sha256"],
            sources={**cfg["sources"], Path(__file__).name: digest(Path(__file__))},
            training=len(training),
            inputs=signature(training),
            params=cfg["params"],
            extra=len(ext),
            voice=cfg["voice"],
            sha256=digest(dest),
            history=trace,
            results=results,
            scope="Continues the same reader. Saturated generated families, prior transfer questions are development. Substitution excludes normalized training strings, not task structure or parent exposure. Four channel settings for each text.",
        ),
    )


if __name__ == "__main__":
    run()
