"""Teach an N1 floor encoder to tell an introduction from a request to remain silent."""

import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .floor_refine import (
    contrast,
    dialogue,
    draw,
    emotional_example,
    interval,
    perspective,
    sample,
)
from .growth_language import EDGES, QUESTIONS
from .growth_lessons import draw_name, phrase
from .timeline import batch_text
from .turntaking import load_floor
from .turntaking_phrases import examples


def lesson(r):
    c = r.choice
    name = draw_name(r)
    p = r.random()
    if p < 0.32:
        if r.random() < 0.48:
            act = c(("introduce",) * 4 + EDGES + QUESTIONS)
            text = phrase(r, act, name, draw_name(r))[0]
        else:
            text = (
                c(("先", "咱先", "麻烦先", "你先", "请先", "先来", "我们先", "要不先", "现在先", ""))
                + c(
                    (
                        "认一下",
                        "看看",
                        "提一下",
                        "认识一下",
                        "数数",
                        "找找",
                        "记下",
                        "想想",
                        "问问",
                        "聊聊",
                        "介绍一下",
                        "认识下",
                        "研究一下",
                        "想了解",
                        "猜一下",
                        "想知道",
                        "说说",
                        "分辨一下",
                        "跟我讨论一下",
                        "别忘了",
                    )
                )
                + name
            )
        return text + c(("", "。", "呀", "？", "吧", "")), "ordinary"
    if p < 0.45:
        subject = (
            c(
                (
                    "我正在介绍",
                    "我会说说",
                    "我想提提",
                    "我刚认识了",
                    "咱先看看",
                    "我要讲的东西叫",
                    "先认识一下",
                )
            )
            + name
        )
        kind, request = c(
            (
                ("mute", "先别回我"),
                ("mute", "请别说话"),
                ("mute", "你不要回答"),
                ("mute", "不用回应"),
                ("mute", "你先不要开口"),
                ("mute", "暂时不要给我回复"),
                ("hold", "还没说完呢"),
                ("hold", "等会儿我再叫你回答"),
                ("hold", "等我讲完再答"),
                ("hear", "听我说就好"),
                ("hear", "我想要你听我说说"),
            )
        )
        parts = (subject, request) if r.random() < 0.55 else (request, subject)
        return c(("，", "。", " ", "！", "")).join(parts), kind
    return r.choices(
        (emotional_example, perspective, interval, contrast, draw, sample, dialogue),
        weights=(32, 14, 9, 12, 14, 8, 11),
    )[0](r)


@torch.no_grad()
def audit(model):
    rng = random.Random(17789)
    names = [
        "".join(
            rng.choices(
                "席鸢琴蚕草茎络笛烟蓟片筐珊辞伞苞铭瓦澄花栀瑞瞳柚遥椒韵筷盏歌", k=rng.randint(2, 6)
            )
        )
        for _ in range(128)
    ]
    probes = dict(
        old=list(examples(True)),
        name=[
            (p + n, "ordinary")
            for p in ("先认识一下", "先来聊聊这个", "不妨先来了解", "先给我讲讲")
            for n in names
        ],
        quiet=[(f"我还在整理{n}，这会儿先不要说话", "mute") for n in names],
        hold=[(f"我想给你讲讲{n}，等我说完再开口", "hold") for n in names],
    )
    result = {}
    for label, cases in probes.items():
        outs = torch.cat(
            [
                model.distribution([x for x, y in cases[i : i + 64]]).argmax(-1)
                for i in range(0, len(cases), 64)
            ]
        )
        preds = [model.cues[i] for i in outs.tolist()]
        count = sum(
            z == y or (y == "ack" and z == "hear") for (_, y), z in zip(cases, preds, strict=True)
        )
        result[label] = dict(total=len(cases), correct=count)
    return result


def train(steps=1500):
    torch.set_num_threads(2)
    seed = 62149
    torch.manual_seed(seed)
    r = random.Random(seed)
    model = load_floor("n1_attendance")
    report = dict(
        parent=digest(ROOT / "adapters/n1_attendance.pt"),
        source=digest(Path(__file__)),
        seed=seed,
        steps=steps,
        batch=48,
        before=audit(model),
        log=[],
    )
    print(report, flush=True)
    model.encoder.train()
    opt = torch.optim.AdamW(model.encoder.parameters(), lr=0.00013)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000025)
    start = time.monotonic()
    for i in range(1, steps + 1):
        batch = [lesson(r) for _ in range(48)]
        ids, l = batch_text([x for x, y in batch])
        ids.masked_fill_((torch.rand(ids.shape) < 0.045) & (ids >= 8), 3)
        y = torch.tensor([model.cues.index(y) for x, y in batch])
        logits, _, aux = model.encoder(ids, l)
        loss = F.cross_entropy(logits, y, label_smoothing=0.015) + 0.003 * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0:
            sample = dict(step=i, loss=round(loss.item(), 6), seconds=round(time.monotonic() - start, 1))
            print(sample, flush=True)
            report["log"].append(sample)
    report["after"] = audit(model.eval())
    path = ROOT / "adapters/n1_listening.pt"
    torch.save(dict(model=model.state_dict(), cues=model.cues, actions=model.actions), path)
    report.update(sha256=digest(path))
    (ROOT / "results/train_n1_listening.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report["after"], flush=True)


if __name__ == "__main__":
    train()
