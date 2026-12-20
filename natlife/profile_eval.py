"""Can a role refer back to user-specified interests after chat history rolls off?"""

import argparse
import json
from pathlib import Path
import re

from .batch_decode import chat_many, client_for
from .continual import digest
from .galaxy_runtime import Galaxy
from .roles import change
from .transfer_eval import messages

# The named characters and the exact profiles are absent from the curriculum.
PROFILES = [
    ("清歌", "安静", "唱歌", "唱|歌"),
    ("柚夏", "活泼", "弹钢琴", "钢琴|弹|曲"),
    ("晴川", "腼腆", "音乐", "音乐|歌|旋律|耳机"),
    ("月白", "温柔", "写诗", "诗"),
    ("夏树", "开朗", "看星星", "星"),
    ("鹿鸣", "温和", "摄影", "拍|照|摄影|镜头"),
    ("小暖", "乐观", "看书", "书|读"),
    ("白芷", "热情", "跳舞", "舞|跳"),
    ("林舟", "安静", "下棋", "棋"),
    ("花音", "温柔", "画画", "画"),
    ("晚星", "沉稳", "旅行", "旅行|旅途|出发|下一站"),
    ("知秋", "开朗", "养花", "花"),
]


def evaluate(path):
    client = client_for(path, threads=4)
    inputs = []
    cases = []
    for name, mood, hobby, pattern in PROFILES:
        q = f"可以扮演{name}嘛？"
        persona = change(q)
        definition = f"她是一个{mood}的女孩，喜欢{hobby}。"
        new = change(definition, persona)
        for kind, body in [
            (
                "receive",
                [persona.packet(), *messages(definition, [(q, f"我是{name}。你希望我是什么样的？")])],
            ),
            ("recall", [new.packet(), *messages("你平时有什么爱好？", [("早安。", "早上好呀！")])]),
        ]:
            lane, prepared = Galaxy.prepare(body)
            assert lane == "roles"
            inputs.append(prepared)
            cases.append(
                dict(
                    name=name,
                    kind=kind,
                    definition=definition,
                    query=body[-1]["content"],
                    pattern=pattern,
                )
            )
    answers = chat_many(client, inputs, 48)
    for r, text in zip(cases, answers, strict=True):
        r.update(response=text, passed=bool(re.search(r["pattern"], text) and "Galaxy" not in text))
        print(r["name"], r["kind"], r["passed"], text)
    counts = {
        kind: sum(c["passed"] for c in cases if c["kind"] == kind) for kind in ("receive", "recall")
    }
    report = dict(
        adapter=str(path),
        sha256=digest(path),
        cases=cases,
        counts=counts,
        audit=client.fw.finish_audit(),
    )
    Path(f"natlife/results/profile_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    evaluate(p.parse_args().path)
