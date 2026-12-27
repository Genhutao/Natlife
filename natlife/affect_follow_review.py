"""Fresh post-bundle cases, including emotional reversals and unrelated requests."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from random import Random

import torch

from .affect_follow import NAME, propose
from .affect_follow_check import DAY, conversation, respond, system
from .affect_follow_eval import key
from .affect_follow_fit import ban, rows
from .affect_follow_transfer import REPHRASE
from .concept_train import ROOT
from .continual import digest
from .impulse_session import read
from .reception_session import marker

OUTSIDE = (
    "我能换个话题聊吗？",
    "那你跟我讲个冷笑话好了。",
    "哦，另一个问题，你会画画吗",
    "要不还是等等，你先别回答",
    "等我想想再说啊",
    "你不要替我做决定",
    "先听我把后半截讲完啊",
    "其实我现在只想安静地躺会儿",
    "那就不提这件事啦",
    "我想咨询一下别的事情。",
    "好，回到刚才的算术题吧。",
    "别急，我还在打字",
    "能不能不要反问我？",
    "能先别问了吗？",
    "这不是我自己的经历，是朋友告诉我的。",
    "她说自己只想听安慰，不想听分析。",
    "不，是小许周末很难受，我替他问的。",
    "你该不会又以为是我吧？",
    "你刚问过我的同事吗？",
    "你想聊聊你自己吗？",
    "轮到我问了，你最怕什么？",
    "那我问你，你说的他是谁？",
    "你要不反过来问问我呢",
    "我刚才给你提了几个问题？",
    "你替她说句话好么",
    "把刚才那两句话照抄下来",
    "请解释一下‘你是怎么想的？’这句话",
    "那次是谁让我猜的？",
    "我没有责怪你呀",
    "我确实没说你理解反了",
    "其实你讲得挺准的",
    "我当时想错了，跟你没关系。",
    "他没理解错你吧？",
    "不是说你误会了，是他误会了。",
    "好吧我已经没那么沮丧了。",
    "可现在我觉得特别踏实",
    "哈哈，终于顺利通过了！",
    "刚刚有点害怕，现在回到家了。",
    "我和姐姐都挺开心的。",
    "你觉得我听错了没？",
    "我今天说话是不是太快了",
    "行，我知道怎么做了，谢谢。",
    "明天周几？",
    "你知道大连今天冷不冷吗？",
    "把三百一十五除以七呢？",
    "你是谁，叫什么名字？",
    "你陪我玩角色扮演，先扮只白猫。",
    "上星期那把钥匙放到哪了？",
    "你是怎么知道我名字的？",
    "小狗是不是很可爱？",
    "我刚才送给你什么啦",
    "要不要给我分一点饼干？",
    "你刚才有没有给过我什么？",
    "现在帮我安排下周的行程吧。",
    "？？你记得我喜欢吃什么吗",
    "啊？那她今天来不来啊？",
    "你问我是谁，我也想知道你是谁。",
    "你不用安慰我了，好吗？",
)
FRESH = (
    ("怎么一下子问起这个了？", "doubt"),
    ("干啥这样说？", "doubt"),
    ("你指的是什么呀？", "doubt"),
    ("你说这话我没太懂。", "doubt"),
    ("咦？？", "doubt"),
    ("这话咋理解呀", "doubt"),
    ("你刚才问我的那个问题是什么来着", "readback"),
    ("刚才没看见，你问我啥？", "readback"),
    ("上句话里你在问我哪件事？", "readback"),
    ("你说岔了，我想讲的不是这回事。", "repair"),
    ("你这样理解就有点偏了", "repair"),
    ("我的意思可不是刚才那样啊", "repair"),
    ("今天可以哄哄我么", "comfort"),
    ("我只想让你陪我坐一阵子", "comfort"),
    ("借我一个拥抱行不行", "comfort"),
)
REVERSE = (
    ("我现在心里很难过。", "sad", "我现在很高兴！", "happy", "surprise"),
    ("我现在非常开心！", "happy", "我现在有点难过。", "sad", "comfort"),
    ("我很高兴。", "happy", "只是我朋友很伤心。", "other", "defer"),
    ("我非常难过。", "sad", "我家的钥匙在抽屉里。", "other", "defer"),
)


def reverse(net, s1, m1, s2, m2):
    c = conversation(net, s1, "嗯，我听到了。", m1)
    c.turn += 1
    c.affect_trace, d = net.affective.step(c.affect_trace, s2, c.turn, DAY)
    # Use the actual neural renderer if it has a grounded response. The last two
    # controls deliberately deliver no new emotional observation.
    speech = d.realize(0) if d.active else ""
    line = speech or "嗯，我听到了。"
    out = dict(
        text=line,
        style=m2,
        intention=m2,
        signal=m2,
        ended=True,
        outgoing=True,
        role="none",
        sources=[2],
        affective=d.metrics(),
    )
    c.tape = c.tape.record(s2, line, DAY, c.turn)
    c.live_flow = replace(
        c.live_flow, context=replace(read(c, DAY, out), delivery=marker(out)), heard=7.0, said=7.0
    )
    q = respond(c, "？", 8.0, 0)
    return dict(
        first=s1,
        second=s2,
        source_line=line,
        angle=q["report"]["angle"] if q else "defer",
        current=d.metrics(),
        out=q,
    )


def review(net):
    items = []
    for label, group in (("outside", [(x, "defer") for x in OUTSIDE]), ("fresh", FRESH)):
        c = conversation(net)
        for text, want in group:
            p = propose(c, text, DAY, 1, 6.0)
            actual = p.details["move"] if p else "defer"
            items.append(
                dict(
                    group=label,
                    text=text,
                    want=want,
                    actual=actual,
                    ok=actual == want,
                    line=p.text if p else "",
                )
            )
    for s1, m1, s2, m2, expected in REVERSE:
        trial = reverse(net, s1, m1, s2, m2)
        items.append(
            dict(
                group="reverse",
                text=s2,
                want=expected,
                actual=trial["angle"],
                ok=trial["angle"] == expected,
                trial=trial,
            )
        )
    return items


def overlaps():
    wanted = {
        key(t)
        for t in (
            *OUTSIDE,
            *(t for t, _ in FRESH),
            *(t for t, _ in REPHRASE),
            *(s for row in REVERSE for s in (row[0], row[2])),
        )
    }
    config = json.loads((ROOT / "results" / ("train_" + NAME + ".json")).read_text("utf8"))
    overlap = {}
    for name, signature in config["parents"].items():
        meta = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
        if digest(ROOT / "adapters" / (name + ".pt")) != signature:
            raise RuntimeError("parent digest mismatch")
        r = Random(meta["seed"])
        extra = meta.get("expanded", False)
        bad, seen = ban(extra), set()
        for _ in range(meta["steps"]):
            for text, _, _ in rows(r, meta["batch"], bad, extra):
                seen.add(key(text))
        if len(seen) != meta["unique"]:
            raise RuntimeError("generator revision mismatch")
        overlap[name] = sorted(wanted & seen)
    return overlap


def main(save):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(NAME)
    trial = review(net)
    hits = overlaps()
    print(hits)
    skip = {k for group in hits.values() for k in group}
    score = Counter()
    for row in trial:
        g = row["group"]
        row["overlap"] = (
            key(row["text"]) in skip or g == "reverse" and key(row["trial"]["first"]) in skip
        )
        if not row["overlap"]:
            score[g + "_total"] += 1
            score[g + "_ok"] += int(row["ok"])
        if not row["ok"] or g == "reverse":
            print(row)
    result = dict(
        name=NAME,
        comparisons=trial,
        digest=digest(ROOT / "adapters" / (NAME + ".pt")),
        normalized_overlap=hits,
        counts=dict(score),
    )
    print(score)
    if save:
        with (ROOT / "results" / ("review_" + NAME + ".json")).open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    main(**vars(p.parse_args()))
