"""Negated assertions, fronted constraints and common-noun companions."""

import json
import random
from hashlib import sha256

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_verify_fit import RESERVED, assess, signature
from .occasion_verify_lessons import PAST, SKY, clock, mark, meal, people, place, render
from .occasion_verify_model import LIMIT, SCHEMA, Verifier, encode
from .occasion_verify_referent import NAME as PARENT
from .occasion_verify_referent import lesson as replay

NAME = "occasion_verify_v5"
HOLD = {
    bytes.fromhex(v)
    for v in (
        "763d4e51e726b21233a863d8f5557432962bffa1b035c79e5e04faa3e3256186",
        "3f92656563f59f8ca9e534ea02319dd6ba7d38fcab23bf82a0983d4a652061c5",
        "a5573d6a506add160d9f7bf995f8485049243e06282f6c7b0ee3013007648bc7",
        "eb28b59c06c6a7927b60369c381dde78859c89fc0ef7e34cf81eba54928d23f9",
        "3c963ac735a5944e6733b13c4703f65c3d324e77b8ab863889e6dc7ee8191b7c",
        "cf9cd27bb8fd8f21859c9845cfa4371231a0da2f2283d5e2413f200e8d9340df",
    )
}


def lesson(r):
    if r.random() < 0.61:
        return replay(r)

    def p(s):
        return r.choice(s.split("|"))

    past = p(PAST)
    date, day, period = clock(r, "")
    subject = p("我|我|||我")
    friend = mark(
        "person",
        p(
            "朋友|朋友|同事|老师|家人|队友|同学|室友|邻居|同桌|亲戚|妈妈|同事们|同伴|伙伴|外婆|舅舅|闺蜜|好友|老同学|表弟|奶奶|叔叔|女友|爱人"
        ),
    )
    who = r.choice((people(r), people(r), friend))
    site = r.choice(
        (
            place(r),
            place(r),
            mark(
                "place",
                p(
                    "楼下|楼上|老屋|河边|店里|巷口|树下|桥下|亭子里|家里|院里|水塘边|食堂|河畔|门外|餐厅|小馆|街边|小区|雨棚下|后门|饭馆|湖边|山脚下|餐馆|那家店|桥头|单位|市场"
                ),
            ),
        )
    )
    item, kind, verb = meal(r)
    if r.random() < 0.39:
        kind, item = r.choice((("soup", mark("food", "汤")), ("porridge", mark("food", "粥"))))
        verb = p("吃|喝|喝|喝")
    eat = verb + p("|||过|的|了|了碗|了一碗|的那碗") + item
    sky = r.randint(1, 8)
    weather = mark("weather", r.choice(SKY[sky].split()))
    prefix = p("||||||||给我想想，|我记得|上回说的|我记得，|对了，|那次|其实|你说|你提到|之前说的")
    neg = r.random() < 0.49
    question = r.random() < 0.52
    act = "check" if question else "claim"
    join = (
        p("不是|不是|不是|并不是|可不是|并非|绝不是")
        if neg
        else p("是|是|是|真的是|应该是|明明是|好像是|就是")
    )
    ending = (
        p("吗？|吗|嘛？|吧？|吧|对吗|，对吧|是吧？|？|来着？|对不对？")
        if question
        else p("。|。|。|。||啊。|的。|！")
    )
    x = r.random()
    if x < 0.23:
        beginning = r.choice((date + subject, subject + date, "我", date))
        group = p("跟|和|同|跟|和") + r.choice((friend, friend, who)) + p("||一起|一块儿|一起去|")
        where = r.choice(("", "", "在" + site))
        return render(beginning + group + where + eat + p("||。|。|了。|。|呀。"))
    if x < 0.45:
        if r.random() < 0.82:
            date, day, period = "", -1, 0
        where = "在" + site
        partner = p("跟我|陪我|和我|跟我一起|陪着我|跟我一块儿|和我一起")
        if r.random() < 0.21:
            return render(
                prefix
                + date
                + where
                + partner
                + eat
                + p("的是谁|的那个人是谁|那位是谁|的同伴是谁")
                + "？",
                "ask",
                "person",
                False,
                kind,
                0,
                day,
                period,
            )
        pattern = r.choice(
            (
                where + partner + eat + p("的|的人|的那个人|的那位") + join + who,
                where + join + "跟" + who + eat,
                where + eat + p("那次的同伴|时陪我的|的那个人|那次跟我一起的") + join + who,
            )
        )
        return render(prefix + date + pattern + ending, act, "person", neg, kind, 0, day, period)
    if x < 0.75:
        at = p("||||当时|那会儿|那天|天气|那时|外面|的天气|天气|天气情况")
        particle = p("|有|个|") if not neg else ""
        phrase = prefix + past + at + join + particle + weather + ending
        return render(phrase, act, "weather", neg, "none", sky)
    if x < 0.83:
        phrase = (
            prefix
            + p("那里|那儿|地点|那个地方|那家餐厅|那次去的地方|那次去的|上次去的|那次去的那家店")
            + join
            + site
            + ending
        )
        return render(phrase, act, "place", neg)
    if x < 0.90:
        phrase = (
            prefix + p("那位|上次陪我的|同伴|那次跟我一起的|那回陪我的|我那位朋友") + join + who + ending
        )
        return render(phrase, act, "person", neg)
    if x < 0.96:
        phrase = prefix + past + subject + verb + p("的|的那碗|的东西") + join + item + ending
        return render(phrase, act, "food", neg, kind)
    return render(
        prefix
        + p("他说|朋友说|同学问|假设|如果|明天|我没问|我没有说过|我没提过|你为什么觉得|她以为|请复述")
        + past
        + join
        + weather
        + ending,
        "block",
    )


def train(seed=1513039, steps=2400):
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
        "occasion_verify_conditions.py": digest(ROOT / "occasion_verify_conditions.py"),
    }
    if files != {p: digest(ROOT / p) for p in files}:
        raise ValueError("changed parent")
    net = Verifier()
    net.load_state_dict(old["model"])
    seen = {v.tobytes() for v in old["hashes"].numpy()}
    start = len(seen)
    exclusion = ROOT / "results" / "occasion_verify_initial02.json"
    if digest(exclusion) != old["meta"]["excluded_report"]:
        raise ValueError("changed exclusion set")
    public = json.loads(exclusion.read_text(encoding="utf8"))["cases"]
    keep = (
        HOLD
        | RESERVED
        | {signature(v) for c in public for v in (*c["events"], *(p["line"] for p in c["probes"]))}
    )
    prior = seen & keep
    dev = set()
    rng = random.Random(seed)

    def draw(validation=False):
        data = []
        while len(data) < 80:
            text, y, m = lesson(rng)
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
    opt = torch.optim.AdamW(net.parameters(), lr=0.00059, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    history = [{"step": 0, **assess(net, validation)}]
    print(history[0], flush=True)
    for step in range(1, steps + 1):
        x, y, tags = draw()
        drop = torch.rand(x.shape) < torch.where((tags == 1) | (tags == 2), 0.09, 0.003)
        *heads, spans = net(x.masked_fill(drop & x.gt(3), 3))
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
        "excluded_report": digest(exclusion),
        "prior_overlap": len(prior),
        "prior_extra_cases": len(prior & HOLD),
        "validation": len(dev),
        "history": history,
        "sources": files,
        "scope": "Synthetic fronted arguments, negation and common nouns. All normalized probes "
        "from the first development report and six supplementary diagnostics were excluded "
        "from this stage. Validation grammar shared. No user history or live API.",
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
