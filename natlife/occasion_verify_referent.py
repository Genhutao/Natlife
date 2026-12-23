"""Keep identity questions about an episodic role apart from speaker identity."""

import json
import random
from hashlib import sha256

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_verify_fit import RESERVED, assess, signature
from .occasion_verify_focus import NAME as PARENT
from .occasion_verify_focus import contrast
from .occasion_verify_lessons import PAST, SKY, clock, mark, meal, people, place, render
from .occasion_verify_model import LIMIT, SCHEMA, Verifier, encode

NAME = "occasion_verify_v4"


def lesson(r):
    if r.random() < 0.72:
        return contrast(r)

    def p(s):
        return r.choice(s.split("|"))

    lead = p(
        "||||||||||你说|你说的|我说的|你提到的|我记得|对了，|前面说的|之前的|你还记得|刚才提到的|之前提到的|刚才说的|记得|你记得|想问问|我想确认一下，"
    )
    past = p(PAST)
    person, venue = people(r), place(r)
    neg = r.random() < 0.29
    join = (
        p("不是|不是|难道不是|并不是|可不是|不是叫|不叫")
        if neg
        else p("是|是|是|是|是不是|是叫|叫|叫做|真的是|真是|会不会是|就是|是不是叫")
    )
    suffix = p(
        "吗|吗？|？|吗？|吗|吧？|吧|，对吗|，对不对|来着？|嘛？|，是吧？|呀？|，没记错吧|么？|对吧？"
    )
    act = "check"
    if r.random() < 0.12:
        act, suffix, join = "claim", p("。|。||的。|啊。"), ("不是" if neg else "是")
    item, food, verb = meal(r)
    eat = verb + p("|了|过|的|那碗|的那份|过那碗|那份|过的") + item
    a = r.random()
    if a < 0.34:
        role = p(
            "那位|那个人|那个人|那个人|同伴|那个朋友|那个人|那人|同行者|同伴的名字|陪我的人|那个同伴|同去的人|跟我一起的人|那位朋友|那个人的名字|那位的名字|我的同伴|我那位朋友|一块儿去的那个人|跟我一起的那个人|那天去的那位|那回同行的|和我一起的|一起去的那位|陪着我的那位|陪我的|那人名字|当时那位|跟着我去的|那家伙|那个伙伴|同行的人"
        )
        return render(lead + role + join + person + suffix, act, "person", neg)
    if a < 0.47:
        role = p("跟我|跟我一起|陪我|和我一起|与我|同我|和我|跟我一块儿|陪着我") + eat
        who = p("的|的那个人|的人|那位|的那位|的朋友|的是不是那位|的同伴|的那位朋友")
        return render(lead + role + who + join + person + suffix, act, "person", neg, food)
    if a < 0.60:
        what = p(
            "那家店|那地方|那个地方|那个地方的名字|那家饭店|去的地点|上次的地点|那次的地点|地点|去的地方|我去的那个地方|那条街|那家馆子|我们去的地方|那里|那儿|那一处"
        )
        return render(lead + what + join + venue + suffix, act, "place", neg)
    if a < 0.72:
        prefix = r.choice((past, "", "我", "我" + past, past + "我", "我当时", "我那天"))
        noun = p("的|的那份|的东西|的那碗|的那道菜|的东西|的那一份|的那一碗")
        return render(lead + prefix + verb + noun + join + item + suffix, act, "food", neg, food)
    if a < 0.8:
        date, day, period = clock(r, "")
        sky = r.randint(1, 8)
        link = p("不是|难道不是|没|没有") if neg else p("是|是不是|有没有|真的|是否|真的是")
        weather = mark("weather", r.choice(SKY[sky].split()))
        if day <= 0:
            date, day, period = past, -1, 0
        return render(
            lead + date + p("|||天气|那天|外面|当时") + link + weather + suffix,
            "check",
            "weather",
            neg,
            "none",
            sky,
            day,
            period,
        )
    if a < 0.88:
        role = p("那位|那个人|那个人|那个朋友|那人|跟我一起去的人|陪我的人|我的同伴|跟我一起的|同行的人")
        return render(
            lead + role + p("是谁|叫啥|叫什么|叫什么名|叫什么名字|是哪一位|叫什么来着") + suffix,
            "ask",
            "person",
        )
    outsider = p(
        "我|你|她|他|他们|你们|我自己|我的名字|你的名字|我的朋友的名字|我家人|小猫|它|我同事的姓名|我爸的名字|我妈妈"
    )
    return render(lead + outsider + join + person + suffix, "block")


def train(seed=3117507, steps=1700):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    weights = ROOT / "adapters" / (NAME + ".pt")
    result = ROOT / "results" / (NAME + "_train.json")
    if weights.exists() or result.exists():
        raise FileExistsError(weights)
    old = restore(PARENT)
    sources = {
        **old["meta"]["sources"],
        "occasion_verify_referent.py": digest(ROOT / "occasion_verify_referent.py"),
    }
    if sources != {p: digest(ROOT / p) for p in sources}:
        raise ValueError("changed parent")
    net = Verifier()
    net.load_state_dict(old["model"])
    net.train()
    seen = {v.tobytes() for v in old["hashes"].numpy()}
    initial = len(seen)
    exclusion = ROOT / "results" / "occasion_verify_initial02.json"
    if digest(exclusion) != old["meta"]["excluded_report"]:
        raise ValueError("changed exclusion set")
    public = json.loads(exclusion.read_text(encoding="utf8"))["cases"]
    keep = RESERVED | {
        signature(v) for c in public for v in (*c["events"], *(p["line"] for p in c["probes"]))
    }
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
    opt = torch.optim.AdamW(net.parameters(), lr=0.00056, foreach=False)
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
    if seen & (dev | RESERVED) or sources != {p: digest(ROOT / p) for p in sources}:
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
        "parent_unique": initial,
        "unique": len(seen),
        "ledger": sha256(hashes).hexdigest(),
        "excluded_report": digest(exclusion),
        "prior_overlap": len(seen & keep),
        "validation": len(dev),
        "history": history,
        "sources": sources,
        "scope": "Synthetic role contrasts with diagnostic exclusions. Validation has no normalized "
        "training strings in common across the four stages, but shares grammar and vocabulary.",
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
    with result.open("x", encoding="utf8") as f:
        json.dump(dict(info, sha256=digest(weights)), f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    train()
