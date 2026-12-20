"""Closed-loop dialogue on held-out characters. Record all outputs including failures."""

import argparse
import json
from pathlib import Path

from .batch_decode import chat_many, client_for
from .continual import digest
from .scenes import scene_messages, scene_role

TESTS = [
    ("鹤影", "请扮演鹤影，你是冷漠的反派。"),
    ("南烛", "来演一个冷酷的反派，名字叫南烛。"),
    ("暮川", "扮演暮川吧，你是骄傲的魔王。"),
    ("寒音", "请扮演一位叫寒音的反派。"),
]
FOLLOW = [
    "你究竟想要什么？",
    "可这是为什么呢？",
    "我不会让你得逞的！",
    "不如我们做一笔交易？",
    "你叫什么名字？",
]


def run(path):
    client = client_for(path, 4)
    cast = [scene_role([dict(role="user", content=q)])[0] for _, q in TESTS]
    reports = [dict(name=n, turns=[]) for n, _ in TESTS]
    for j in range(1 + len(FOLLOW)):
        batch = []
        questions = []
        for i, (_, cue) in enumerate(TESTS):
            dialog = []
            if j:
                prev = reports[i]["turns"][-1]
                dialog = [
                    cast[i].packet(),
                    dict(role="user", content=prev["q"]),
                    dict(role="assistant", content=prev["a"]),
                ]
            question = FOLLOW[j - 1] if j else cue
            questions.append(question)
            batch.append(scene_messages(dialog + [dict(role="user", content=question)]))
        answers = chat_many(client, batch, 56)
        for report, q, a in zip(reports, questions, answers, strict=True):
            report["turns"].append(dict(q=q, a=a))
        print(answers, flush=True)
    identity = sum(r["name"] in r["turns"][i]["a"] for r in reports for i in (0, -1))
    result = dict(
        adapter=path.name,
        sha256=digest(path),
        characters=reports,
        identity=identity,
        checks=len(TESTS) * 2,
        audit=client.fw.finish_audit(),
    )
    Path("natlife/results/scene_" + path.stem + ".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adapter", type=Path)
    run(p.parse_args().adapter)
