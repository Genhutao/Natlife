"""Ground fronted meals and contrast preparation, purchase and consumption."""

import json
import random
from hashlib import sha256

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_verify_conditions import HOLD, lesson
from .occasion_verify_conditions import NAME as PARENT
from .occasion_verify_fit import RESERVED, assess, signature
from .occasion_verify_lessons import PAST, clock, mark, meal, place, render
from .occasion_verify_model import LIMIT, SCHEMA, Verifier, encode

NAME = "occasion_verify_v6"


def topical(r):
    if r.random() < 0.72:
        return lesson(r)

    def p(s):
        return r.choice(s.split("|"))

    word, kind, verb = meal(r)
    if r.random() < 0.47:
        kind, noun = r.choice((("soup", "汤"), ("porridge", "粥"), ("porridge", "稀饭")))
        if r.random() < 0.43:
            noun = (
                "".join(
                    r.choices(
                        "鸭鸽肉鲜山药海参蛤蜊鸡汤蚌芝燕窝苗花排骨玉米芋头赤豆藕片贝砂锅田螺南瓜鲈蛋白奶干白菜嫩",
                        k=r.randint(2, 5),
                    )
                )
                + noun
            )
            kind = "exact"
        word, verb = mark("food", noun), p("喝|喝|喝|吃|吃|喝|点")
    wrong_verb = r.random() < 0.42
    if wrong_verb:
        verb = p(
            "熬|煲|制作|做|煮|热|加热|烧|炖|冲|烹调|烹饪|准备|做过|加料|端|煮好|买|买来|卖|送|打包|打翻|倒掉|洒|拍照|扔掉|送给|端走|拿走"
        )
    where = "在" + place(r) if r.random() < 0.23 else ""
    date, day, period = clock(r, "")
    if r.random() < 0.77:
        date, day, period = "", -1, 0
    subject = p("我|我||我|我是|我|是|我")
    cue = p(
        "||||说起|要说|说实话，|说到|上次说的|还记得|聊起|关于|聊聊|提到|至于|那你说|我们说到|想请你回忆一下|我指的是|回想一下，|对了，|换个问题，|你还记不记得|之前提过的|刚想到"
    )
    topic = p("那碗|那碗|那份|那一碗|那一份|那道|那盘|那次的|上次的|这碗|那顿的|那份|") + word
    later = p("，|，|，|、|。|||呢，") + p(
        "|||当时|那时|那回|那天|那阵子|上次|当初|到底|之前|记得|那会儿|之前提到|那会|那次"
    )
    wh = p(
        "跟谁|和谁|跟哪位|和哪个朋友|跟哪个人|和哪位朋友|跟哪一位|跟哪一个人|和哪一个人|同谁|跟什么人|和什么人|跟谁|和谁|跟哪一位朋友|同哪位|跟哪位同伴"
    )
    join = p("|||一起|一块儿|一块|去|一起去|一道|同去|一同|一起|一块儿去|在一起")
    suffix = p("？|？|啊|来着|来着？|的？|了？|的呀|的呀？|呢|呀|啊？|的|的吧|了吗|呢？|来着呀")
    other = p(
        "谁和我|谁跟我|谁陪我|谁同我|谁跟我|到底谁陪我|有谁和我|哪位和我|哪位陪我|哪位朋友跟我|哪个人跟我|哪个朋友陪我"
    )
    target = "person"
    pos = r.random()
    if pos < 0.41:
        body = (
            date
            + topic
            + later
            + r.choice(
                (
                    subject + wh + join + where + verb,
                    where + subject + wh + join + verb,
                    where + other + join + verb,
                    other + join + where + verb,
                    subject
                    + where
                    + verb
                    + p("的时候跟谁一起|时是谁陪的|那次是跟谁一起|的那回身边有谁"),
                )
            )
        )
    elif pos < 0.58:
        body = (
            date
            + where
            + p("跟我|陪我|和我|和我一块|跟我一起|陪着我")
            + verb
            + p("的|了||过")
            + word
            + p("的谁|的是谁|的朋友是哪一位|的那个人叫啥|的人是哪一位|的同伴是哪位")
        )
    elif pos < 0.84:
        body = (
            date
            + p("|||上回|那天|当时|上次")
            + subject
            + where
            + wh
            + join
            + verb
            + p("的|了|过|的那碗|了碗|的一份|的那份||的|了")
            + word
        )
    else:
        target, where = "place", ""
        body = (
            date
            + topic
            + later
            + subject
            + p("去哪|在哪儿|到底在哪里|去哪里|在什么地方|在哪个地方|是在哪儿|在何处")
            + verb
        )
    if wrong_verb or r.random() < 0.07:
        if not wrong_verb:
            cue = (
                p(
                    "请翻译|如果|别人问我|帮我复述|请重复|她说|你同事问|他们想知道|我没说过|假如问|明天下午"
                )
                + cue
            )
        return render(cue + body + suffix, "block")
    return render(cue + body + suffix, "ask", target, False, kind, 0, day, period)


def train(seed=196037, steps=1900):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    weights = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / (NAME + "_train.json")
    if weights.exists() or report.exists():
        raise FileExistsError(weights)
    old = restore(PARENT)
    files = {
        **old["meta"]["sources"],
        "occasion_verify_topics.py": digest(ROOT / "occasion_verify_topics.py"),
    }
    if files != {p: digest(ROOT / p) for p in files}:
        raise ValueError("changed parent")
    net = Verifier()
    net.load_state_dict(old["model"])
    seen = {v.tobytes() for v in old["hashes"].numpy()}
    start = len(seen)
    keep = HOLD | RESERVED
    excluded = {}
    for tag, field in (("initial02", "cases"), ("broad05_original", "records")):
        source = ROOT / "results" / ("occasion_verify_" + tag + ".json")
        excluded[tag] = digest(source)
        for group in json.loads(source.read_text(encoding="utf8"))[field]:
            if "probes" in group:
                keep.update(signature(p["line"]) for p in group["probes"])
                keep.update(signature(text) for text in group["events"])
            else:
                keep.update(signature(text) for _, text in (*group["questions"], *group["events"]))
    prior = seen & keep
    dev = set()
    rng = random.Random(seed)

    def draw(validation=False):
        data = []
        while len(data) < 80:
            text, y, m = topical(rng)
            key = signature(text)
            if not 0 < len(text) <= LIMIT or key in keep or key in dev or (validation and key in seen):
                continue
            (dev if validation else seen).add(key)
            data.append((text, y, m))
        lines, labels, tags = zip(*data, strict=True)
        x = encode(lines)
        mask = torch.tensor([[-100, *s, *([-100] * (x.size(1) - 1 - len(s)))] for s in tags])
        return x, torch.tensor(labels), mask

    validation = [draw(True) for _ in range(40)]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00048, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00004)
    history = [{"step": 0, **assess(net, validation)}]
    print(history[0], flush=True)
    for step in range(1, steps + 1):
        x, y, tags = draw()
        mask = torch.rand(x.shape) < torch.where((tags == 1) | (tags == 2), 0.08, 0.003)
        *heads, spans = net(x.masked_fill(mask & x.gt(3), 3))
        loss = sum(F.cross_entropy(v, y[:, i]) for i, v in enumerate(heads))
        loss = (
            loss + F.cross_entropy(heads[0], y[:, 0]) + 4 * F.cross_entropy(spans.transpose(1, 2), tags)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 400 == 0 or step == steps:
            history.append({"step": step, **assess(net, validation)})
            print(history[-1], flush=True)
    if (
        seen & (dev | RESERVED)
        or (seen & keep) != prior
        or files != {p: digest(ROOT / p) for p in files}
    ):
        raise ValueError("overlap or changed sources")
    hashes = bytearray(b"".join(sorted(seen)))
    info = {
        "name": NAME,
        "seed": seed,
        "steps": steps,
        "batch": 80,
        "draws": steps * 80,
        "cpu_threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in net.parameters()),
        "parent": digest(ROOT / "adapters" / (PARENT + ".pt")),
        "parent_unique": start,
        "unique": len(seen),
        "ledger": sha256(hashes).hexdigest(),
        "excluded_reports": excluded,
        "prior_overlap": len(prior),
        "validation": len(dev),
        "history": history,
        "sources": files,
        "scope": "Additional synthetic topicalized queries. Development and broader diagnostic turns "
        "excluded by normalized hash from this stage only. Shared validation grammar.",
    }
    with weights.open("xb") as f:
        torch.save(
            {
                "schema": SCHEMA,
                "model": net.state_dict(),
                "meta": info,
                "hashes": torch.frombuffer(hashes, dtype=torch.uint8).view(-1, 32),
            },
            f,
        )
    with report.open("x", encoding="utf8") as f:
        json.dump(dict(info, sha256=digest(weights)), f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    train()
