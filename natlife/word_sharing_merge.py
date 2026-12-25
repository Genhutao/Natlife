"""Can a single parameter merge retain short utterances while learning longer exceptions?

Use calibration pairs separated from all reports. Select by each family,
serialize one model, then evaluate unchanged checks. No ensemble in serving.
"""

import json
from pathlib import Path
from random import Random

import torch

from .word_sharing_course import EMPTY, KNOWN
from .word_sharing_scope import NAME as LATER
from .word_sharing_scope import (
    PARENT,
    ROOT,
    Sharing,
    actors,
    checks,
    contrasts,
    controls,
    digest,
    evaluate,
    holdout,
    normalize,
    rebuild,
    signature,
    write_report,
)

NAME = "n1_word_sharing_temporal"


def source(name):
    cfg = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    m = ROOT / "adapters" / (name + ".pt")
    if digest(m) != cfg["sha256"] or any(digest(ROOT / f) != h for f, h in cfg["sources"].items()):
        raise ValueError("input altered")
    return cfg, torch.load(m, map_location="cpu", weights_only=True)


def calibration(omit):
    # New variations and particle changes. Score a short phrase in all
    # states, holding out the exact strings from acceptance.
    for k, bank in [
        (
            "ask",
            "我也要吃一点儿|我要吃嘛|也要吃呀|我也想吃点东西|我也好想吃呢|呀，我也要吃|让我也尝一小口|喵喵我要吃|也给我留上一口|我想尝上一口|我也得吃|我还要吃喵|俺也想吃啊|我想一起吃呀|我也来一口吧|要吃要吃|我也吃呀|我也想分一口|想吃呀|想吃一口|我也要吃呀喵|也给我一小口呀|我也想要吃呀|好嘛我要吃|我想吃吃看|我也要一起吃|分给我吃一点儿呀",
        ),
        (
            "other",
            "小猫也能吃饼干吗|我能吃红枣吗|我能不能吃葡萄|我能不能吃布丁|小狗可以尝奶油吗|孩子能吃榴莲么|你觉得猫能吃牛肉吗|人可以吃猫罐头吗|我能吃到什么|我能吃冰的吗|猫能尝巧克力吗|小猫咪能吃香菜吗|我现在可以吃桃子吗|猫可以尝奶酪吗|我能吃锅巴么|我可以吃烤鱼吗|我能吃什么味道的|我想吃点什么好呢|猫可以吃橘子吗|我可以吃点什么|山楂我能吃吗|我可以吃苹果吗|我现在可以吃米饭吗|你今天吃了什么啦|你顺顺毛|我也想玩球|我想知道能不能吃|我也要出去|我也要喝点水",
        ),
        (
            "receive",
            "我拿到了啊喵|嘿，收到啦|我接过来啦|猫猫，我接到了|我拿到我的那份了|已经吃到了喵|收到咯|我接到了呀|接到了喵|我接过来了",
        ),
        (
            "protest",
            "你怎么就不分我吃呀|说好的让我吃呢|为什么不让人家吃嘛|干嘛都不给我尝一点|你为什么不肯分我点|我也要吃为什么就没我份|我的那一份呢喵|怎么又不让我尝呢|为什么要一个人偷吃呀|你为啥不分点给我吃呀",
        ),
        (
            "decline",
            "你先拿回去我不想要了|这份我不要啦|嗯，我不吃了哦|还是留给你吃吧|算了哦我不要了|先收起来，我不吃|我不吃了拿回去吧|不想吃了嗯|我不要了喵|不用给我吃了谢谢",
        ),
        (
            "sad",
            "呜呜呜，猫猫居然不给我吃|呜呜为什么不让我也吃一口|呜呜你吃独食！|好委屈，小猫不分我一点|嘤嘤嘤刚才为什么不分我点|呜呜为什么不给人家一口|呜呜你全吃了也不分我|呜你怎么都不给我留一口",
        ),
    ]:
        for s in bank.split("|"):
            if normalize(s) in omit:
                continue
            for c in (KNOWN[0], KNOWN[2], KNOWN[3], EMPTY):
                if c == EMPTY and k in ("decline", "receive"):
                    continue
                yield s, c, "protest" if k == "sad" else k, "", k == "sad"


def run():
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    one, before = source(PARENT)
    two, after = source(LATER)
    train, development = rebuild(one)
    seen = {normalize(x[0]) for x in train}
    tests = dict(
        previous=development,
        replay=[x for x in checks() if normalize(x[0]) not in seen],
        controls=list(controls()),
        transfer=list(holdout()),
    )
    keys = {normalize(t) for rs in tests.values() for t, *_ in rs}
    data = {}
    r = Random(two["seed"])
    for i in range(two["draws"]):
        for s, k in contrasts(r):
            u = normalize(s)
            if u in seen or u in keys:
                continue
            c = r.choice(KNOWN + ([EMPTY] * 6 if k in ("other", "ask", "protest", "sad") else []))
            data[u] = (s, c, "protest" if k == "sad" else k, "", k == "sad")
    hold = set(r.sample(sorted(data), 1500))
    if signature([x for k, x in data.items() if k not in hold]) != two["inputs"]:
        raise ValueError("rehearsal mismatch")
    tests["holdout"] = [x for k, x in data.items() if k in hold]
    tests["narrator"] = list(actors())
    dev = list(calibration(seen | keys | set(data)))
    net = Sharing.load(PARENT).reader

    def merged(f):
        return {
            n: torch.lerp(v, after["reader"][n], f) if v.is_floating_point() else v
            for n, v in before["reader"].items()
        }

    report = []
    for j in range(11):
        alpha = j / 10
        net.load_state_dict(merged(alpha))
        stats = evaluate(net, dev, 0)
        gm = [x["passed"] / x["count"] for x in stats["groups"].values()]
        report.append(
            dict(
                alpha=alpha,
                passed=stats["passed"],
                groups=stats["groups"],
                score=round((min(gm) + sum(gm) / len(gm)) / 2, 7),
            )
        )
        print(j, stats["passed"], len(dev), report[-1]["score"], flush=True)
    win = max(report, key=lambda x: (x["score"], x["passed"], -abs(x["alpha"] - 0.5)))
    net.load_state_dict(merged(win["alpha"]))
    out = {k: evaluate(net, v) for k, v in tests.items()}
    print(win["alpha"], [(k, d["passed"], d["count"]) for k, d in out.items()], flush=True)
    with path.open("xb") as f:
        torch.save({**before, "reader": net.state_dict()}, f)
    sources = {
        **two["sources"],
        **{k: digest(ROOT / k) for k in ("word_sharing_scope.py", Path(__file__).name)},
    }
    write_report(
        dst,
        dict(
            parents=[one["sha256"], two["sha256"]],
            sources=sources,
            sha256=digest(path),
            calibration=signature(dev),
            samples=len(dev),
            curve=report,
            selected=win["alpha"],
            results=out,
            scope="One parameter set selected by worst and mean calibration class accuracy. No execution-time ensemble. Past regressions influenced the new calibration families. Transfer has been inspected previously.",
        ),
    )


if __name__ == "__main__":
    run()
