"""Structural audit of neural document recall, distinct from natural-language transfer."""

import argparse
import json
import random
import time
from collections import Counter, defaultdict

import torch

from .concept_train import ROOT
from .continual import digest
from .paragraph import BlockReader, blocks
from .paragraph_train import expand
from .synthetic_long import build

UNRELATED = (
    "我这两天有点不开心。",
    "你喜欢散步吗",
    "给我推荐一首曲子吧",
    "那你能演小猫咪吗？",
    "圆有几条边？",
    "帮我整理一下这篇文章的主要内容。",
    "你好啊",
    "你别生气",
    "今晚风大吗",
    "为什么会有月食呀",
)
NOVEL = ("霜叶", "明溪", "安扬", "画眉", "郁秋", "青羊", "宁淮", "松凉", "零岚", "荷水", "砚之", "问春")


def audit(name="n1_paragraph", seed=14311734, rounds=3):
    rng = random.Random(seed)
    torch.set_num_threads(2)
    model = BlockReader.load(name)
    result = defaultdict(Counter)
    samples = []
    sizes = []
    t = time.monotonic()
    for i in range(rounds * 25):
        scene = build(i, seed)
        text = "".join(scene["lines"])
        lines = blocks(text)
        memory = model.remember(lines)
        sizes.append((len(text), len(lines), memory.nbytes))
        unrelated = rng.choice(UNRELATED)
        bad = model.recall(memory, unrelated)
        result["all"].update(
            off_topic=1, false_reply=int(bool(bad.value)), false_route=int(bad.relevant >= 0.7)
        )
        for idx, q in enumerate(scene["questions"]):
            assert q["expected"] not in NOVEL
            parts, refs, slot = expand(scene, q)
            assert lines == parts
            answer = q["expected"]
            where = set(k + 1 for k in refs)
            out = model.recall(memory, q["q"])
            absent = [model.recall(memory.without(ref), q["q"]).value for ref in refs]
            unneeded = rng.choice([j for j in range(len(lines)) if j not in refs])
            drop = model.recall(memory.without(unneeded), q["q"])
            alt = rng.choice(NOVEL)
            changed = model.recall(
                model.remember([ln.replace(answer, alt) for ln in lines]), q["q"].replace(answer, alt)
            )
            hit = out.value == answer and out.answer_slot == slot + 1
            exact = where == set(out.supports)
            row = dict(
                n=1,
                correct=int(hit),
                all_sources=int(exact),
                complete=int(hit and exact),
                necessary=len(absent),
                silence=sum(not x for x in absent),
                all_silent=int(not any(absent)),
                stable=int(drop.value == answer),
                replaced=int(changed.value == alt),
                rigorous=int(
                    hit and exact and not any(absent) and drop.value == answer and changed.value == alt
                ),
            )
            for k in ("all", scene["kind"], "depth_" + str(i % 5)):
                result[k].update(row)
            if not row["rigorous"] or i < 25:
                samples.append(
                    dict(
                        serial=i,
                        item=idx,
                        question=q["q"],
                        answer=answer,
                        needed=sorted(where),
                        read=out.report(),
                        remove_needed=absent,
                        remove_other=drop.value,
                        replacement=alt,
                        recomputed=changed.value,
                    )
                )
        if i % 25 == 24:
            print(i + 1, dict(result["all"]), flush=True)
    report = dict(
        model=name,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        seed=seed,
        rounds=rounds,
        scope="Unseen data, seen grammar. Independent natural transfer must be assessed separately.",
        results=dict(result),
        maximum_by_chars=max(sizes),
        seconds=round(time.monotonic() - t, 2),
        examples=samples,
    )
    path = ROOT / "results" / ("audit_" + name + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", dest="name", default="n1_paragraph")
    p.add_argument("--seed", type=int, default=14311734)
    p.add_argument("--rounds", type=int, default=3)
    audit(**vars(p.parse_args()))
