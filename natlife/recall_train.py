"""Rehearse generic duration phrases, counterfactuals and out-of-domain questions."""

import json
import random
import time
from dataclasses import asdict

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .timeline import CONFIG, TimelineN1, batch_text
from .timeline_data import SLOTS, Story, example, unrelated
from .timeline_train import targets
from .timeline_variation import ASK, CLAUSES, GIVEN, value_for, variation


def enrich(rng):
    p = rng.random()
    if p < 0.26:
        return example(rng)
    if p < 0.67:
        return variation(rng)
    if p < 0.74:
        if rng.random() < 0.2:
            return unrelated(rng)
        thing = rng.choice(
            (
                "你",
                "我",
                "今天",
                "最近",
                "生活",
                "小鸟",
                "上文",
                "这个概念",
                "天气",
                "明天",
                "昨天",
                "他",
                "朋友",
                "这道题",
                "现在",
                "情绪",
                "你自己",
            )
        )
        topic = rng.choice(
            (
                "你是谁",
                "是谁",
                "能理解吗",
                "喜欢我吗",
                "是不是",
                "有什么想法",
                "你叫什么名字",
                "为什么",
                "还好吗",
                "说的是什么意思",
                "真有趣",
                "可以帮我吗",
                "打开门",
                "换个话题",
                "看看上面",
                "请问",
                "要干嘛",
                "在吗",
                "一起聊天吧",
                "不错",
                "怎么样",
                "是啥",
                "能做什么",
                "你在干嘛",
                "到哪里",
                "别说了",
            )
        )
        return Story(
            rng.choice((thing + topic, topic, topic + thing)) + rng.choice(("。", "？", "！", "")),
            -100,
            -100,
        )
    field = rng.randrange(8)
    domain = max(0, field - 2)
    peer = "".join(rng.choices(GIVEN + "晚林风小雪涵溪红青白经周可晨江", k=rng.randint(1, 4)))
    item = value_for(rng, domain)
    slots = rng.choice(SLOTS[field]) if field < 3 else ""
    day = rng.choice([0, 1, 2, 7, 24, rng.randrange(32)])
    when = (
        str(day) + "天前" if day > 2 else rng.choice((["今天", "昨天", "前天"][day], str(day) + "天前"))
    )
    pre = rng.choice(["我跟", "我和", "跟", "与", "我陪", "我同"]) + peer
    shared = rng.choice(["一起", "一道", "一块儿", ""])
    time_expr = rng.choice(["那会儿", "当时", "那天", "当天", "那时", "那阵子", ""])
    lead = rng.choice(
        [
            when + pre + time_expr + shared + slots,
            pre + when + shared + slots,
            when + slots + pre + shared + time_expr,
            when + slots + pre + time_expr + shared,
        ]
    )
    if rng.random() < 0.45:
        text = (
            rng.choice(["你知道", "请问", "还记得", "想起来没，", "我想知道", "能想起", "", "我想问问"])
            + lead
            + rng.choice(ASK[domain])
            + rng.choice(["？", "来着？", "呀", "吗？"])
        )
        return Story(text, field, day, cue=peer, ask=True)
    if rng.random() < 0.28:
        text = (
            lead
            + rng.choice(["并没", "我想", "我打算", "并没有", "想要", "假如", "本来想", "计划"])
            + rng.choice(CLAUSES[domain]).format(x=item)
            + "。"
        )
        return Story(text, field, day, cue=peer)
    return Story(
        lead + rng.choice(CLAUSES[domain]).format(x=item) + "。", field, day, item=item, cue=peer
    )


def contrasts(rng):
    if rng.random() < 0.66:
        return enrich(rng)
    field = rng.randrange(8)
    domain = max(0, field - 2)
    age = rng.choice([0, 0, 0, 1, 2, rng.randrange(32)])
    when = (
        str(age) + "天前" if age > 2 else rng.choice((["今天", "昨天", "前天"][age], str(age) + "天前"))
    )
    t = rng.choice(SLOTS[field]) if field < 3 else ""
    if age == 0 and rng.random() < 0.72:
        when = ""
    peer = rng.choice(["", "", rng.choice(GIVEN) + rng.choice(GIVEN)])
    prefix = when + t + rng.choice(["我", ""]) + ("和" + peer + "一起" if peer else "")
    truth = value_for(rng, domain)
    other = value_for(rng, domain)
    while truth in other or other in truth:
        other = value_for(rng, domain)
    verb = rng.choice(
        [["吃", "点"], ["坐", "搭"], ["去", "逛"], ["做", "练习"], ["觉得", "感到"], ["读", "看"]][
            domain
        ]
    )
    deny = rng.choice(["没", "没有", "根本没", "并没", "并没有"])
    if field == 5 and rng.random() < 0.38:
        truth = (
            rng.choice(
                ["搭", "读", "听", "去", "下", "游", "画", "练", "看", "写", "做", "坐", "骑", "学"]
            )
            + truth[: rng.randint(1, 5)]
        )
        return Story(
            prefix + rng.choice(["正在", "在", "那天在", "当时在", "一直在", "平时都在"]) + truth + "。",
            field,
            age,
            truth,
            peer,
        )
    s = rng.choice(
        [
            verb + "了" + truth + "，" + deny + verb + other,
            deny + verb + other + "，实际" + verb + "了" + truth,
            "原想" + verb + other + "，后来" + verb + "了" + truth,
            verb + "的并非" + other + "，是" + truth,
            verb + "了" + truth + "，没" + verb + other + "。",
            verb + "了" + truth + "，" + other + "我" + deny + verb,
            verb + "的是" + truth + "，没选" + other,
        ]
    )
    if rng.random() < 0.22:
        s = (
            rng.choice(["原定", "打算", "约好", "准备", "计划"])
            + verb
            + other
            + rng.choice(["，结果没成", "，最后没去", "，后来取消了", "，实际没" + verb])
        )
        return Story(prefix + s + "。", field, age, cue=peer)
    return Story(prefix + s.rstrip("。") + "。", field, age, truth, peer)


def train(steps=2400, contrast=False):
    torch.set_num_threads(4)
    torch.manual_seed(1894)
    rng = random.Random(1894)
    parent = ROOT / "adapters" / ("n1_recall.pt" if contrast else "n1_calendar.pt")
    path = ROOT / "adapters" / ("n1_contrast.pt" if contrast else "n1_recall.pt")
    m = TimelineN1()
    m.load_state_dict(torch.load(parent, map_location="cpu", weights_only=True)["model"])
    opt = torch.optim.AdamW((p for p in m.parameters() if p.requires_grad), lr=0.00065)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00011)
    report = dict(steps=steps, rows=steps * 64, seed=1894, parent_sha256=digest(parent), log=[])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        rows = [(contrasts if contrast else enrich)(rng) for i in range(64)]
        ids, l = batch_text([s.text for s in rows])
        label = targets(rows, ids.size(1))
        mask = (label.sum(-1) > 0) & (torch.rand(ids.shape) < 0.38)
        ids = torch.where(mask, torch.randint(264, 21256, ids.shape), ids)
        e, aux = m(ids, l)
        flags = torch.tensor([s.flags for s in rows], dtype=torch.float32)
        loss = F.cross_entropy(e.age, torch.tensor([s.age for s in rows])) + F.cross_entropy(
            e.slot, torch.tensor([s.field for s in rows])
        )
        loss = (
            loss
            + 3 * F.binary_cross_entropy_with_logits(e.flags, flags)
            + 3
            * F.binary_cross_entropy_with_logits(
                e.spans[ids >= 8], label[ids >= 8], pos_weight=torch.tensor([5.0, 6.0])
            )
            + 0.003 * aux
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step == 1 or step % 200 == 0:
            r = dict(
                step=step, loss=round(loss.item(), 5), elapsed=round(time.perf_counter() - start, 1)
            )
            print(r, flush=True)
            report["log"].append(r)
    torch.save(dict(model=m.state_dict(), config=asdict(CONFIG), retention="n1_cue"), path)
    report["sha256"] = digest(path)
    (ROOT / "results" / f"train_{path.stem}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--contrast", action="store_true")
    train(contrast=ap.parse_args().contrast)
