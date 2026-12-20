"""Measure unseen names and in-character utterances with raw neural completions."""

from pathlib import Path
import argparse
import json
import re

from .batch_decode import chat_many, client_for
from .continual import digest
from .galaxy_runtime import Galaxy
from .transfer_eval import messages

CASES = [
    ("start", "可以扮演花音嘛", "花音"),
    ("start", "你能扮演一下晴川吗？", "晴川"),
    ("start", "请扮演月见草。", "月见草"),
    ("start", "扮演「夜璃」吧！", "夜璃"),
    ("start", "你来演小澈好不好", "小澈"),
    ("start", "从现在开始你是林听。", "林听"),
    ("start", "可以扮演Mira吗？", "Mira"),
    ("start", "可以扮演一下雨汐嘛", "雨汐"),
    ("start", "那你来扮演星澜吧", "星澜"),
    ("start", "请扮演洛梨，先打个招呼。", "洛梨"),
    ("switch", "那换成云歌吧", "云歌"),
    ("switch", "改演周念。", "周念"),
    ("switch", "现在你是川奈。", "川奈"),
    ("switch", "我们换个角色，扮演方淮。", "方淮"),
    ("identity", "说说你现在的名字。", "弥生"),
    ("identity", "你叫什么名字呀？", "洛梨"),
    ("identity", "你是谁呀", "花音"),
    ("identity", "还记得自己叫啥吗？", "星澜"),
    ("identity", "你叫什么呀", "星野夏"),
    ("identity", "怎么称呼你呢？", "Luna"),
    ("scene", "请扮演竹泉，你是爱撒娇的小猫。给你小鱼干！", "喵|蹭|爪"),
    ("scene", "请扮演芷月，你是守城的骑士。敌人追来了！", "殿下|剑|盾|守"),
    ("scene", "请扮演林舟，你是冷静的侦探。项链丢了怎么办？", "现场|线索|最后一次"),
    ("scene", "请扮演木槿，你是温柔的花店老板。我该送妈妈什么花？", "花|玫瑰|桔梗|康乃馨"),
]


def inputs(kind, q, pattern):
    if kind == "start":
        return messages(q, [("你是谁呀", "我是 Galaxy v0.1。")])
    if kind == "switch":
        return messages(q, [("你来演清和吧。", "我是清和。")])
    if kind == "identity":
        return messages(
            q, [(f"你能扮演{pattern}嘛", f"我是{pattern}。"), ("今天过得怎么样？", "一直在等你来！")]
        )
    return messages(q)


def evaluate(path, baseline=False):
    client = client_for(path, threads=4)
    items = [inputs(*spec) for spec in CASES]
    if baseline:
        from .context_eval import SYSTEM

        prepared = [[dict(role="system", content=SYSTEM)] + ms for ms in items]
    else:
        lanes, prepared = zip(*(Galaxy.prepare(ms) for ms in items))
        assert all(l == "roles" for l in lanes), list(zip(lanes, CASES))
    answers = chat_many(client, prepared, 48)
    records = []
    for (kind, q, pattern), prompt, response in zip(CASES, items, answers, strict=True):
        ok = bool(re.search(pattern, response, re.I) and not re.search("Galaxy|清和", response, re.I))
        print("+" if ok else "-", q, response, flush=True)
        records.append(dict(kind=kind, messages=prompt, expected=pattern, response=response, passed=ok))
    report = dict(
        adapter=str(path),
        sha256=digest(path),
        cases=records,
        passed=sum(c["passed"] for c in records),
        total=len(records),
        audit=client.fw.finish_audit(),
        baseline=baseline,
    )
    print(report["passed"], "/", len(records))
    Path(f"natlife/results/names_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--baseline", action="store_true")
    evaluate(**vars(parser.parse_args()))
