"""Separate incidental weather and time words inside names from true conditions."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_aspect import ASPECT as PARENT
from .occasion_aspect_fit import batch_loss
from .occasion_lessons import QUESTIONS, SKY, clock, draw, pick, tagged
from .occasion_model import SCHEMA, OccasionReader
from .occasion_variants import example, mark
from .reading_replay import norm

NAME = "n1_occasion_binding"


def collision(r):
    """Keep arguments fixed and vary the actual weather independently."""

    def p(options):
        return pick(r, options)

    cue = r.choice("雨晴风雪暖雾冷夏冬春秋月晨阳冰霜霞晚雷云岚寒露虹朝星光宁夕曦兰清城竹山")
    who = mark(
        "person",
        p("小|阿|冷|林|钟|夏|周|安|程|陆|南|叶|方|叶|张|许|凌|慕|吴|宋|" + cue)
        + cue
        + p("||||||姐|同学|哥|老师|儿|儿|青|晴|安|童|阳|瑶"),
    )
    site = mark(
        "place",
        p(
            "流云|北风|西山|春风|晨曦|雪松|夕阳|青云|太阳|阳光|冷泉|风雨|晨光|云雾|暖阳|迎春|月光|小寒|听雨|风铃|晚霞|春雨|江心|夜雨|春雪|彩虹|雪山|寒山|天晴|夏日|山下|秋月|南山|紫竹|宁静|夏天|天阳|夜市|晴空|繁星|晴川|朝阳|雷峰|映雪|回风|雪花|青山|双河|晨雨"
        )
        + p(
            "苑|公园|小店|面馆|书店|广场|餐厅|茶楼|馆|街|湖|楼|路|小镇|小卖部|桥|车站|山庄|村|亭|书局|巷|山|书屋|塔|路口|码头|书院"
        ),
    )
    food = mark(
        "food",
        p(
            "凉面|雪糕|冰糖雪梨|冷面|热干面|云吞|雪花酥|冰粉|小笼包|煎饺|荷包蛋|风干肉|雪菜面|热汤|烤鱼|凉粉|老鸭汤|花卷|热狗|冰淇淋|太阳饼|月饼|春卷|雪梨|两个馒头|火烧|雪菜肉丝|冷盘|冰棍|热汤面|面包|烧卖|热粥|苹果|龙须酥"
        ),
    )
    if r.random() < 0.4:
        site = draw(r, "place")
    if r.random() < 0.2:
        who = draw(r, "person")
    if r.random() < 0.4:
        food = draw(r, "food")
    target = r.choice(
        ("none", "none", "none", "food", "food", "food", "person", "place", "weather", "period", "day")
    )
    mode = "query" if target != "none" else "record"
    day = -1 if target == "day" else r.choice([-1, -1, -1, -1, 0, 1, 1, 2, 3, r.randint(4, 22)])
    period = 0 if target == "period" else r.choice((0, 0, 0, 0, 0, 1, 2, 3, 4, 5))
    head = clock(r, day, period)
    peer = p("跟|和|跟|和|和|和|同|与|约了|陪|我跟|我和") + who + p("|||||一块|一起|一起")
    loc = p("在|在|在|去|去了|到了|在|到") + site
    meal = p("吃了|点了|吃的|吃过|点的|尝了|还吃了|吃了一份|吃了个") + food
    v = []
    if target != "person" and r.random() < 0.9:
        v.append(peer)
    if target != "place" and (not v or r.random() < 0.76):
        v.insert(r.randint(0, len(v)), loc)
    if target != "food" and (not v or target == "none" or r.random() < 0.5):
        v.append(meal)
    body = p("我|我|我|我||") + "".join(v)
    end = (
        p("||。|。|呀|啊")
        if mode == "record"
        else p("那次，|那回，|的时候，|那天，|那趟|那一回，|那顿，|那阵子，|时，")
        + p(QUESTIONS[target])
        + p("？|？||呀|呢|来着？")
    )
    when = r.randint(1, 8)
    if target == "weather":
        when = 0
    conditions = r.choice(SKY[when])
    yield tagged(head + body + end, mode, target, day, period, 0), 0
    if when:
        intro = p("|||外面|正好|碰上|当时|那时") + conditions + p("，|，|那天，|的时候，")
        yield tagged(head + intro + body + end, mode, target, day, period, when), 0


def sample_batch(r, batch):
    rows = []
    while len(rows) < batch:
        if r.random() < 0.33:
            rows.extend(collision(r))
        else:
            rows.append(example(r))
    return zip(*rows[:batch], strict=True)


def run(steps=1650, batch=44, seed=263493, threads=2):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = Random(seed)
    directory = ROOT / "adapters"
    dst = directory / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    refs = (
        "occasion_binding_fit.py",
        "occasion_lessons.py",
        "occasion_model.py",
        "occasion_fit.py",
        "occasion_aspect_fit.py",
        "occasion_variants.py",
        "lexical_reader.py",
        "spoken_fit.py",
    )
    sources = {k: digest(ROOT / k) for k in refs}
    start = monotonic()
    net = OccasionReader.load(PARENT)
    training = restore(PARENT)
    for k, v in training["meta"]["sources"].items():
        if digest(ROOT / k) != v:
            raise ValueError("changed parent")
    net.train()
    parameters = list(net.named_parameters())
    fresh = [p for k, p in parameters if k.split(".")[0] in ("cats", "absent", "select", "inside")]
    old = [p for k, p in parameters if all(p is not q for q in fresh)]
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.00023), dict(params=fresh, lr=0.00035)], foreach=False, weight_decay=0.006
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    records = []
    seen = set(training["examples"])
    previous = len(seen)
    del training
    running = Counter()
    for i in range(1, steps + 1):
        rows, omit = sample_batch(rng, batch)
        seen.update(sha256(norm(text).encode()).hexdigest() for text, _, _ in rows)
        loss, stats = batch_loss(net, rows, 0.015 if i < steps * 0.81 else 0.004, omit)
        running.update(stats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 6),
                elapsed=round(monotonic() - start, 2),
                **running,
            )
            print(row, flush=True)
            records.append(row)
            running = Counter()
    if sources != {k: digest(ROOT / k) for k in refs}:
        raise ValueError("changed course")
    info = dict(
        name=NAME,
        steps=steps,
        batch=batch,
        seed=seed,
        parent=digest(directory / (PARENT + ".pt")),
        parent_seen=previous,
        trainable=sum(p.numel() for p in net.parameters()),
        high_rate_params=sum(p.numel() for p in fresh),
        sources=sources,
        seen=len(seen),
        ledger=sha256("".join(sorted(seen)).encode()).hexdigest(),
        log=records,
    )
    with dst.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), meta=info, examples=sorted(seen)), f)
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--threads", type=int, default=2)
    run(**vars(cli.parse_args()))
