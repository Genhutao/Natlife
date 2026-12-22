"""Synthetic development-only wording. No held-out audit language is imported."""

import argparse
from random import Random

import torch

from .statement_source import CHECKPOINT, StatementReader
from .statement_source_course import Example, sample
from .statement_source_metrics import measure


NAMES = "黎曼 安冬 萧禾 陈欣 李杏 叶舟 申辉 云平 柳儿 小岳 费主任 张警官 老朱".split()
ITEMS = "斑纹瓷杯 棕色木板 古琴 黑胶碟 灯笼 浅粉围巾 漆盒 档案卡 竹席".split()
PLACES = "钟亭 北原 明溪巷 诊室 南营 客栈 江北 龙宫 新校园 码头边".split()
RELAY = "说 提起 提到 向我透露 写在纸条上 说起 讲 传话说 转述道 转述说 提醒我 在电话中讲 告诉我".split()
FAMILIAR = "说 提到 向我透露 留言说 讲 传话说 转述道 写道 告诉我".split()


def words(r, depth, mode):
    ex = Example()
    ends = []
    for _ in range(depth):
        speaker = r.choice(NAMES)
        ex.mark("source", speaker)
        left, right = r.choice([("「", "」"), ("“", "”"), ("『", "』")])
        ex.add(r.choice(FAMILIAR if mode == "familiar" else RELAY) + left)
        ends.append(right)
    x, h = r.choice(ITEMS), r.choice(NAMES)
    place, actual = r.sample(PLACES, 2)
    if mode == "listener":
        ex.mark("source", r.choice(NAMES))
        ex.add(r.choice(("听人说", "听说", "听朋友讲", "告诉我说", "听到消息说")))
    form = r.choice(("H误以为X还在P", "H一直认为X放在P", "H本来以为X在P"))
    first = ex.emit("belief", form, x=x, h=h, p=place)
    for terminal in reversed(ends):
        ex.close(terminal)
    if mode == "contrast":
        ex.add("，可后来")
        second = r.choice(("A调查后确认X就在P", "A查了一遍，X其实在P", "A已核实，X放在P", "A核实后认定它在P"))
        ex.emit("verified", second, a=r.choice(NAMES), x=x, p=actual, prior=first)
    ex.add("。")
    return ex


def panels(count=100):
    r = Random(610733)
    return {
        "ordinary": [sample(r) for _ in range(4 * count)],
        "familiar_long": [words(r, r.choice((6, 10, 16, 24)), "familiar") for _ in range(count)],
        "diverse_long": [words(r, r.choice((6, 10, 16, 24)), "diverse") for _ in range(count)],
        "listener": [words(r, r.randrange(3), "listener") for _ in range(count)],
        "contrast": [words(r, r.randint(1, 5), "contrast") for _ in range(count)],
    }


def run(path, count=100):
    torch.set_num_threads(2)
    net = StatementReader.load(path)
    for group, rows in panels(count).items():
        score, misses = measure(net, rows, examples=1)
        print(group, {k:score.get(k,0) for k in (
            "events", "exact", "claims", "place", "status", "holder", "has_holder", "chain",
            "has_chain", "wrong_factual_pair", "missing_all", "hallucinated",
        )})
        for row, result in misses:
            print(row.text[:120], [(s.status, s.holder.text if s.holder else None,
                    s.subject.text if s.subject else None, s.place.text, len(s.chain)) for s in result.claims])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refined", action="store_true")
    run(CHECKPOINT.with_name("statement_source_refined.pt") if p.parse_args().refined else CHECKPOINT)

