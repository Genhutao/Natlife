"""Frozen-weight transfer tests. Unscripted language and longer streams outside the generator."""

import json

import torch

from .concept_eval import load
from .concept_session import Session
from .concept_train import ROOT
from .continual import digest

FROZEN = "n1_dialogue"
PROBES = [
    (["有人把票夹放到了抽屉里。", "抽屉在客厅。"], "票夹在哪个房间？", "客厅"),
    (["把相机塞进包裹。", "包裹搁在教室。", "谈谈相机。"], "它最后放在哪个房间？", "教室"),
    (["把照片放进盒子。", "盒子在书房。", "后来我把盒子带到卧室。"], "照片现在在哪个房间？", "卧室"),
    (["桌上的水杯移到了书架。", "书架在客厅。", "先说说水杯。"], "它直接放在哪里？", "书架"),
    (
        ["电脑放在桌子上。", "桌子放在书房。", "照片放在沙发上。", "沙发在卧室。", "接下来聊电脑。"],
        "它在哪个房间？",
        "书房",
    ),
    (
        ["电脑放在桌子上。", "桌子放在书房。", "照片放在沙发上。", "沙发在卧室。", "接下来聊照片。"],
        "它在哪个房间？",
        "卧室",
    ),
    (["蜡笔收进箱子。", "箱子在厨房。", "钱包在客厅。"], "我的手表在哪里？", "问"),
    (["橡皮在办公桌上。", "我没把橡皮放进包裹。"], "橡皮在包裹里吗？", "否"),
    (["医生和经理同组。", "经理今天很紧张。", "医生心情不错。"], "如何回应医生的队友？", "等"),
    (["医生和经理同组。", "经理今天很生气。", "医生心情不错。"], "如何回应医生的队友？", "听"),
    (["哥哥和姐姐是搭档。", "姐姐感觉难过。", "妹妹感觉开心。"], "哥哥的搭档需要什么回应？", "陪"),
    (["哥哥和姐姐是搭档。", "姐姐感觉开心。", "妹妹感觉难过。"], "哥哥的搭档需要什么回应？", "赞"),
    (["邮票夹在日记里。", "日记被装进箱子。", "箱子在仓库。"], "邮票在哪个房间？", "仓库"),
    (["手机放在沙发上。", "沙发在客厅。", "假设沙发在厨房。"], "手机实际在哪个房间？", "客厅"),
    (["蜡烛在盒子里。", "盒子在卧室。", "但我从盒子里取走了蜡烛。"], "蜡烛现在在哪个房间？", "问"),
    (
        [
            "我们谈的是苹果。",
            "苹果放在箱子里。",
            "箱子在教室。",
            "现在聊聊手机。",
            "手机放在沙发。",
            "沙发在办公室。",
        ],
        "它在哪个房间？",
        "办公室",
    ),
]


def run(name=FROZEN):
    torch.set_num_threads(2)
    path = ROOT / "adapters" / (name + ".pt")
    m = load(path)
    report = dict(sha256=digest(path), manual=[], delay=[])
    for turns, query, target in PROBES:
        s = Session(m)
        for text in turns:
            s.record(text)
        row = s.predict(query)
        report["manual"].append(
            dict(turns=turns, query=query, target=target, correct=row["token"] == target, **row)
        )
    report["correct"] = sum(r["correct"] for r in report["manual"])
    for gap in [0, 1, 2, 4, 8, 16, 32, 64, 128, 240, 256]:
        s = Session(m)
        for text in ["照片放在箱子。", "箱子在书房。", "接下来聊照片。"]:
            s.record(text)
        for i in range(gap):
            s.record(["橙子在桌子上。", "电脑放在沙发。", "手机在包裹里。", "铅笔在盒子。"][i % 4])
        direct = s.predict("照片在哪个房间？")
        pointer = s.predict("它在哪个房间？")
        report["delay"].append(dict(gap=gap, explicit=direct, pronoun=pointer))
    print([(r["token"], r["target"]) for r in report["manual"]], report["correct"])
    print([(r["gap"], r["explicit"]["token"], r["pronoun"]["token"]) for r in report["delay"]])
    (ROOT / "results" / ("n1_stress.json" if name == FROZEN else name + "_stress.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    run(*sys.argv[1:])
