"""CMRC 2018 (Cui et al., CC BY-SA 4.0) and independently sampled revision episodes.

The corpus is optional and stays local. See N1_READING.md for provenance.
Question-blind segmentation makes preprocessing identical on train and dev.
"""

import json
from dataclasses import dataclass
from functools import lru_cache
from random import Random

from .concept_train import ROOT
from .continual import digest
from .fact_exercises import Exercise
from .fact_model import LENGTH
from .timeline import symbols

FILES = {
    "train": "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    "dev": "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
}


def length(text):
    return sum(1 for _ in symbols(text))


def split(context, width=54):
    """Partition text by original characters without using the label to select boundaries."""
    if width < 4:
        raise ValueError("symbol window too narrow")
    start = 0
    while start < len(context):
        end = start
        n = 0
        stop = None
        while end < len(context):
            ch = context[end]
            n += length(ch)
            if n > width:
                break
            end += 1
            if ch in "。！？；\n" and n > width // 3:
                break
            if ch in "，、：, " and n > width // 2:
                stop = end
        if n > width and stop is not None:
            end = stop
        yield start, context[start:end]
        start = end


@dataclass(frozen=True)
class Item:
    row: Exercise
    answers: tuple[str, ...]
    source: str


def parse(paragraph):
    context = paragraph["context"]
    parts = list(split(context))
    turns = tuple(text for _, text in parts)
    for qa in paragraph["qas"]:
        texts = tuple(dict.fromkeys(a["text"] for a in qa["answers"] if a["text"].strip()))
        for a in qa["answers"]:
            answer = a["text"]
            start = a["answer_start"]
            if answer not in texts or context[start : start + len(answer)] != answer:
                continue
            if length(answer) > LENGTH or length(qa["question"]) > 76:
                continue
            for i, (offset, text) in enumerate(parts):
                local = start - offset
                if local >= 0 and local + len(answer) <= len(text):
                    row = Exercise("reading", turns, qa["question"], ((i, local, local + len(answer)),))
                    yield Item(row, texts, qa["id"])
                    break
            else:
                continue
            break


@lru_cache(maxsize=2)
def corpus(part):
    path = ROOT / "adapters" / "corpora" / "cmrc2018" / f"cmrc2018_{part}.json"
    if digest(path) != FILES[part]:
        raise ValueError(f"unexpected {part} data")
    result = []
    total = 0
    for article in json.loads(path.read_text(encoding="utf8"))["data"]:
        for p in article["paragraphs"]:
            total += len(p["qas"])
            result.extend(parse(p))
    return tuple(result), total


def reading(rng: Random, turns=5):
    entry = rng.choice(corpus("train")[0])
    row = entry.row
    i, l, r = row.answers[0]
    # Sample a local training window at varying offsets. Full paragraphs are used for evaluation.
    start = rng.randint(max(0, i - turns + 1), min(i, max(0, len(row.turns) - turns)))
    evidence = row.turns[start : start + turns]
    spans = ((i - start, l, r),)
    if len(evidence) > 1 and rng.random() < 0.14:
        reduced = evidence[: i - start] + evidence[i - start + 1 :]
        if all(a not in "".join(reduced) for a in entry.answers):
            evidence = reduced
            spans = ()
    return Exercise(row.family, evidence, row.question, spans)


def revisions(rng: Random, heldout=False):
    """Earlier and later statements have the same syntax; recency alone is insufficient."""
    names = (
        "新月 冬青 长风 朝云 江海 瑞安 小古 木棉 海棠 星子"
        if heldout
        else "雪松 小北 陶陶 枫叶 阿真 珊珊 文清 章鱼 小白 飞飞 小胡 金子 丸子 阿竹 安歌"
    ).split()
    things = (
        "烤梨 青椒面 豆腐卷 抹茶蛋糕 菠萝包 粥 牛肉饼 鱼香茄子 胡辣汤 粤式点心"
        if heldout
        else "烧麦 肠粉 咖啡 粽子 香蕉 煎饺 凉面 米粥 苹果 茶叶蛋 鸡汤 三明治 葱油饼 椒盐虾 南瓜饼 芒果布丁 酸奶"
    ).split()
    a, b, c = rng.sample(names, 3)
    values = rng.sample(things, 8)
    pairs = [a, a, b, b, c, c, a, b]
    rng.shuffle(pairs)
    first = rng.choice([True, False])
    if heldout:
        phrasing = "照之前的记录，{}{}选的是哪样？"
        mode = "头一次" if first else "到最后"
        phrase = "{}跟我说，想要一份{}。"
    else:
        phrasing = rng.choice(
            [
                "{}{}点的是什么？",
                "{}{}选了什么呀",
                "你记得{}{}要的哪样吗",
                "{}{}想吃什么",
                "{}{}说要什么？",
            ]
        )
        mode = rng.choice(
            ["最初", "起先", "开始", "刚开始", "一开始", "第一次", "原来"]
            if first
            else ["现在", "最后", "最新", "最终", "最近一次", "后来", "到底"]
        )
        phrase = rng.choice(
            ["{}点了{}。", "{}要{}", "{}想吃{}。", "{}说要一份{}。", "{}要的是{}。", "这次{}选择了{}。"]
        )
    turns = tuple(phrase.format(n, v) for n, v in zip(pairs, values, strict=True))
    i = [k for k, s in enumerate(pairs) if s == a][0 if first else -1]
    left = turns[i].index(values[i])
    return Exercise(
        "initial" if first else "current",
        turns,
        phrasing.format(a, mode),
        ((i, left, left + len(values[i])),),
    )
