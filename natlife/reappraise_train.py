"""Rehearse attribution, changed feelings and the direction of teaching. Training only."""

import json
import time
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .stance import LABELS, Empathy
from .stance_lessons import Stance
from .stance_train import batch
from .timeline import batch_text


def change(r):
    pick = lambda a: r.choice(a.split("|"))
    head = pick(
        "其实|我想说的是|说实话|我保证|我想想，|真的，|你放心，|别担心，|还好|好啦，|说真的，|那会儿我很难受，|放学那会儿挺难过，|之前还在哭，|一开始我很担心，|刚才心里不好受，但|前几天睡不好，但||||||"
    )
    me = pick(
        "我|我|我|我自己|我这会儿|我现在|这会儿我|现在我|此刻我|现在已经|现在|这会儿|早就|我心里|已经|||"
    )
    tail = pick("啦|。|。|呀|了呀|了！|，可以换个话题了|，好多了|，没事了|了啊|啦。|了|了|了")
    mood = r.choice(("sad", "sad", "angry", "anxious", "lonely"))
    feeling = pick(
        dict(
            sad="难过|伤心|难受|低落|失落|委屈|悲伤|沮丧|郁闷|不高兴",
            angry="生气|愤怒|气愤|恼火|烦躁",
            anxious="紧张|焦虑|害怕|担心|慌了|害怕了|担忧",
            lonely="寂寞|孤单|孤独|觉得孤单",
        )[mood]
    )
    p = r.random()
    if p < 0.4:
        text = (
            head
            + me
            + pick("真的|确实|已经|早就|现在|真的已经|其实|当真|||||")
            + pick(
                "不|不再|没那么|一点也不|真的不|已经不|早就不|不怎么|再也不|没有之前那么|不太|完全不|不觉得|没再|并不"
            )
            + feeling
            + tail
        )
        return Stance(text, "relieved", "plain", "self")
    if p < 0.56:
        text = (
            head
            + pick("我|现在我|我现在|我其实|我自己|此刻我")
            + pick(
                "还挺|还是好|依然很|确实很|特别|真有点|仍然很|还在|真的很|非常|有点|并没有不|没有说不|不是不|还是很"
            )
            + feeling
            + pick("。|呢|啊|呀||")
        )
        return Stance(text, mood, "plain", "self")
    if p < 0.67:
        text = (
            pick("我哥哥说|她告诉我|我同事说自己|小姜|我妈妈|小陈今天|他现在")
            + pick("真的|确实|已经|早就|再也|")
            + pick("不再|没那么|一点也不|不|已经不")
            + feeling
            + tail
        )
        return Stance(text, "neutral", "plain", "other")
    if p < 0.76:
        return Stance(
            pick("演出|你扮演|请装作|模仿一个|你演|能不能表现出|假装你现在|给我表演一下")
            + feeling
            + pick("的样子|的感觉|给我看看|吧|的人|的表情|"),
            "neutral",
            "plain",
            "fiction",
        )
    if p < 0.87:
        return Stance(
            pick("今天真高兴，|真好呀，|太棒了，|开心，|好开心！|好消息，|我终于|我今天总算")
            + pick(
                "比赛拿奖了|找到工作了|拿到了证书|通过了答辩|通过了笔试|考过了|过了考试|成功了|顺利毕业啦|考上了大学|把工作做完了|实现了愿望|学会了骑车|等到通知了|签了合同|通过了考试|中了奖|考试及格啦|把卷子写完了"
            )
            + pick("！||呀|。"),
            "happy",
            "plain",
            "self",
        )
    return Stance(
        pick(
            "那我|我|我想|你愿意让我|要不要让我|你想让我|我能不能|可不可以让我|我可不可以|我准备|我来|能让我"
        )
        + pick("教教你|给你示范|教你|训练你|告诉你|让你学会|指导你|教会你")
        + pick(
            "怎么表达|怎样聊天|说话|怎么跟我聊天|如何下棋|几个词|写一句诗|说中文|新知识|怎么说话|聊天的方式|怎么答题|这些|"
        )
        + pick("么|呀|吗|行不行|可以不|？|好不好|呢"),
        "neutral",
        "plain",
        "unknown",
    )


def train(
    steps=4500, *, seed=642111, name="n1_reappraise", parent="n1_felt", sample=change, source=__file__
):
    r = Random(seed)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = Empathy.load(parent).train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00017)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.000031)
    report = dict(
        steps=steps,
        seed=seed,
        batch=36,
        parent=digest(ROOT / f"adapters/{parent}.pt"),
        source=digest(Path(source)),
        trainer=digest(Path(__file__)),
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        if r.random() < 0.51:
            ids, l, targets = batch(r, 36, felt=True)
        else:
            rows = [sample(r) for _ in range(36)]
            ids, l = batch_text([row.text for row in rows])
            targets = [
                torch.tensor([v.index(getattr(row, key)) for row in rows])
                for v, key in zip(LABELS, ("mood", "intent", "owner"), strict=True)
            ]
        a, b, c, _, aux = net(ids, l)
        loss = 0.003 * aux + sum(
            F.cross_entropy(x, y, label_smoothing=0.019) for x, y in zip((a, b, c), targets, strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i in (1, steps) or i % 400 == 0:
            row = dict(step=i, seconds=round(time.monotonic() - start, 1), loss=round(loss.item(), 6))
            report["log"].append(row)
            print(row, flush=True)
    path = ROOT / f"adapters/{name}.pt"
    torch.save(dict(model=net.state_dict(), labels=LABELS), path)
    report["sha256"] = digest(path)
    (ROOT / f"results/train_{name}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
