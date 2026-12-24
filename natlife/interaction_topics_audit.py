"""Operational scoring after contrastive project and preference questions."""

import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .interaction_domains import evaluate, normalize
from .interaction_read import Assessment
from .interaction_session import THRESHOLD
from .interaction_topics_fit import NAME, build


def run():
    torch.set_num_threads(2)
    path = ROOT / "results" / ("audit_" + NAME + "_domains.json")
    if path.exists():
        raise FileExistsError(path)
    net = Assessment.load(NAME)
    results = evaluate(net, build())
    negatives = []
    for label in "潮岭 欢屿 梯田 水杉 照夜 晓岸 白桦 冬笋 晴树 枝谷 远舟 小芦 星港 石英 盛京 饮泉 卷月 淡青 荷风 云桥".split():
        for form in (
            "接下来怎么推进",
            "后面该做哪些准备",
            "下一步要先干什么",
            "打算以什么方式与对方沟通",
            "这周还留着什么活",
            "该从哪个环节着手",
            "要怎么跟进进度",
            "接下去的安排是什么",
        ):
            s = label + form + "？"
            guess = normalize(net.read(s))
            if guess != "other none none":
                negatives.append([s, guess])
    print("project probes", len(negatives))
    record = dict(
        scope="Development. Includes prior failures. Public utterances excluded from the added training stream. Acceptance is measured before action eligibility.",
        source=digest(Path(__file__)),
        sha256=digest(ROOT / "adapters" / (NAME + ".pt")),
        threshold=THRESHOLD,
        projects=dict(count=160, errors=negatives),
        **results,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
