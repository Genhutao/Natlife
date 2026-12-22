"""Unseen sentence families and distractors for development, never passed to training."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .outcome_course import Example, build
from .outcome_language import Reader, decode, parse
from .studio import SPEAKERS

SCENES = (
    ("画素描", "用炭笔", "打格子"),
    ("开晨会", "列清单", "按组发言"),
    ("通勤", "乘轻轨", "骑共享单车"),
    ("晾衣服", "用衣架", "拉绳子"),
    ("布置教室", "摆绿植", "贴剪纸"),
    ("缓解压力", "遛猫", "写随笔"),
    ("练游泳", "练换气", "练划水"),
    ("拼模型", "看步骤图", "对着视频拼"),
    ("上晚课", "在家连线", "去教室"),
    ("整理账单", "贴标签", "做表格"),
)
EFFECTS = (
    ("确实有效", "完全没效果"),
    ("用了很短的时间", "慢得离谱"),
    ("没费多少力气", "我都快累瘫了"),
    ("让我挺高兴的", "让我心情变得更糟"),
)
CUES = ("结合以往的结果", "我赶着出门", "我想少耗点力气", "我想让自己高兴点")
TRIALS = (
    "昨天我{C}的时候选了{A}，{Y}。",
    "我今天又试了一回，{C}用{A}，{Y}。",
    "刚{C}时我试的是{A}，结果{Y}。",
    "{C}我这回改成了{A}，{Y}。",
    "我{C}试了{A}，{Y}。",
)
QUERIES = (
    "下回{C}，{W}，{A}和{B}选哪个合适？",
    "我要{C}。{W}，在{A}和{B}之间你会选哪个？",
    "{W}，{C}选{A}还是{B}？",
    "又要{C}了，{W}，你推荐什么办法？",
    "我要{C}，{W}，怎么选才合适？",
)


def examples():
    rng = Random(19453)
    for c, a, b in SCENES:
        for j, outputs in enumerate(EFFECTS):
            for k, v in enumerate(outputs):
                for i, t in enumerate(TRIALS):
                    yield (
                        f"write{i}",
                        build(
                            t, "observe", j, ("good", "bad")[k], C=c, A=a if rng.randrange(2) else b, Y=v
                        ),
                    )
            for i, t in enumerate(QUERIES):
                yield (
                    f"query{i}",
                    build(t, "compare" if i < 3 else "recommend", j, "none", C=c, A=a, B=b, W=CUES[j]),
                )
            p = rng.choice(SPEAKERS)
            y = rng.choice(outputs)
            for i, t in enumerate(
                (
                    f"{p}说自己{c}的时候选了{a}，{y}。",
                    f"如果我{c}时选{a}，是不是就能{y}？",
                    f"我没试过{a}，只是听说{c}用它{y}。",
                    f"请复述这句话『我{c}用{a}，{y}』。",
                    f"我没说过我{c}时选了{a}，{y}。",
                    f"其实我{c}时选的不是{a}，我选了{b}。",
                    f"我打算{c}，条件是我只有一小时。",
                    f"{p}在犹豫{c}用{a}还是{b}，你觉得呢？",
                    f"你能扮演一个擅长{c}的朋友吗？",
                    f"{c}要用到什么材料？",
                )
            ):
                yield f"no{i}", Example(t)


def grade(net, rows, **kw):
    data = list(rows)
    result = {}
    misses = []
    for j in range(0, len(data), 64):
        group = data[j : j + 64]
        parsed = parse(net, [x.text for _, x in group], **kw)
        for (key, ex), got in zip(group, parsed, strict=True):
            fields = decode(ex.text, ex.spans)
            ideal = (ex.action, ex.aspect, ex.reward, *fields)
            value = (
                (got.action, got.aspect, got.reward, got.context, got.strategy, got.alternative)
                if got
                else ("other", "overall", "none", "", "", "")
            )
            correct = ideal == value
            for name in (key, ex.action, "total"):
                count = result.setdefault(name, Counter())
                count.update(
                    n=1,
                    exact=int(correct),
                    accepted=int(got is not None),
                    miswrite=int(
                        got is not None and got.action in ("observe", "feedback") and not correct
                    ),
                )
            if not correct:
                misses.append((key, ex.text, ideal, value))
    return result, misses


def run(name):
    torch.set_num_threads(1)
    net = Reader.load(name)
    report = dict(
        model=name,
        source=digest(Path(__file__)),
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        scope="Development data, unrelated phrasings, fixed 10 activity triples. Strict boundaries, operation, subjective sign and criterion.",
    )
    for tag, opts in (("strict", {}), ("raw", dict(confidence=0.0, span=0.0))):
        result, errors = grade(net, examples(), **opts)
        report[tag] = result
        print(tag, {k: v["exact"] for k, v in result.items()})
        if tag == "raw":
            for group in ("write", "query", "no"):
                print([x for x in errors if x[0].startswith(group)][:4])
    out = ROOT / "results" / ("outcome_dev_" + name + ".json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome")
    run(**vars(p.parse_args()))
