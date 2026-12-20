"""Separate 32-day retention benchmark with unseen names, contents and phrasing variants."""

import argparse
import json
import random
from datetime import date, timedelta

import torch

from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text
from .trace_memory import Timeline, load_timeline

START = date(2028, 2, 17)
NAMES = "若宁 沐禾 柯然 阿南 瑞喜 棠棠 乔薇 沈岚 苏桐 陆枫 林梦 迟墨 小禾 小宁 安安 悠然".split()
ITEMS = [
    "小笼包 小米粥 鸡蛋饼 油茶 全麦面包 烤馒头 蒸玉米 鲜肉包".split(),
    "酸辣粉 豌豆面 牛肉河粉 羊肉串 菌菇饭 蛋包饭 猪排饭 海带汤".split(),
    "灌汤包 红烧鱼 萝卜炖肉 豆腐煲 粉蒸肉 烤串 麻辣烫 芹菜牛肉".split(),
    "轮渡 顺风车 面包车 摩托车 小巴 夜班车 电动自行车 轻轨".split(),
    "陶艺馆 天文馆 湿地公园 老街 海湾广场 科技馆 码头 水族馆".split(),
    "学法语 听播客 做手工 攀岩 踢足球 排练 游泳 搭积木".split(),
    "欣慰 怅然 担忧 迷茫 烦躁 惊喜 舒畅 惊讶".split(),
    "山海经 论语 史记 唐诗选 雪国 诗经 绿山墙的安妮 呼啸山庄".split(),
]
# This benchmark has no dependency on the training generator.
FORMS = [
    ("我早餐跟{}一起吃了{}。", "{}早餐我跟{}一起吃了什么？"),
    ("中午我和{}一起吃了{}。", "{}中午我和{}一起吃的啥？"),
    ("晚饭我与{}一起吃的是{}。", "{}晚餐我和{}一起吃了啥？"),
    ("我和{}一起坐{}去上班了。", "{}我和{}一起坐什么去的？"),
    ("我跟{}一起去了{}。", "{}我跟{}一起去了哪儿？"),
    ("我和{}一起忙着{}。", "{}我和{}一起干了点啥？"),
    ("我与{}一起感到{}。", "{}我和{}一起是什么心情？"),
    ("我跟{}一起读了《{}》。", "{}我跟{}一起看的书叫什么？"),
]

ANOTHER = [
    ("我早饭陪{}一起吃了份{}。", "记得{}早晨和{}一起吃了什么吗？"),
    ("我在午餐跟{}一起吃的是{}。", "想起{}中午跟{}一起吃的啥了吗？"),
    ("我晚上陪{}一起点了{}。", "你还记得{}晚饭与{}一起吃了啥吗？"),
    ("出门时我与{}一道乘{}。", "还记得{}我和{}一起怎么出门的吗？"),
    ("我跟{}一块儿去了一趟{}。", "那{}我和{}一起去的什么地方？"),
    ("我和{}那天一起在{}。", "{}跟{}一起做了些什么？"),
    ("和{}一起时，我感觉很{}。", "{}我陪{}一起时心情怎么样？"),
    ("当时我与{}一起读的是《{}》。", "想一想{}我陪{}一起读过什么书？"),
]


def encode(m, items):
    for start in range(0, len(items), 64):
        rows = items[start : start + 64]
        events, _ = m.encoder(*batch_text(rows))
        for j in range(len(rows)):
            yield events.row(j)


def simulate(m, rng, repeats, forms):
    stream = []
    truth = {}
    for t in range(32):
        for _ in range(repeats):
            order = list(range(8))
            rng.shuffle(order)
            for k in order:
                value, peer = rng.choice(ITEMS[k]), rng.choice(NAMES)
                text = forms[k][0].format(peer, value)
                stream.append((t, text))
                truth[t, k] = (value, peer, len(stream))
    live = Timeline(m)
    for (t, _), obs in zip(stream, encode(m, [v for _, v in stream]), strict=True):
        live.write(obs, START + timedelta(days=t))
    rows = []
    for (t, k), (value, peer, ref) in truth.items():
        age = 31 - t
        query = forms[k][1].format(str(age) + "天前", peer)
        rows.append((query, age, k, value, ref))
    stats = [dict(exact=0, abstain=0, incorrect_source=0, wrong_value=0) for _ in range(8)]
    misses = []
    now = START + timedelta(days=31)
    for (q, age, k, value, ref), obs in zip(rows, encode(m, [a[0] for a in rows]), strict=True):
        out = live.predict(obs, now)
        reason = (
            "abstain"
            if out["token"] is None
            else "incorrect_source"
            if out["source"] != ref
            else "wrong_value"
            if out["token"] != value
            else "exact"
        )
        stats[k][reason] += 1
        if reason != "exact" and stats[k][reason] <= 2:
            misses.append(
                dict(
                    reason=reason,
                    question=q,
                    source=ref,
                    original=stream[ref - 1][1],
                    age=age,
                    value=value,
                    out=out,
                    age_hat=int(obs.age.argmax()),
                    slot_hat=int(obs.slot.argmax()),
                )
            )
    total = {a: sum(b[a] for b in stats) for a in stats[0]}
    return dict(
        n=len(rows),
        observations=len(stream),
        state_bytes=live.state.weights.numel() * live.state.weights.element_size(),
        fields=stats,
        counts=total,
        errors=misses,
    )


@torch.no_grad()
def run(name):
    torch.set_num_threads(3)
    m = load_timeline(name)
    report = dict(
        encoder=digest(ROOT / "adapters" / (name + ".pt")),
        retention=digest(ROOT / "adapters" / (getattr(m, "retention_name", "n1_retention") + ".pt")),
        seed=30105,
    )
    for group, forms, repeat in (("stream4096", FORMS, 16), ("paraphrased", ANOTHER, 3)):
        result = simulate(m, random.Random(report["seed"]), repeat, forms)
        print(group, result["counts"], flush=True)
        report[group] = result
    (ROOT / "results" / (name + "_days.json")).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="?", default="n1_timeline")
    run(p.parse_args().name)
