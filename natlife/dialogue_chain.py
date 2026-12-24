"""Closed-loop, multi-intent web regression. Only the initial setup can contain a canned assistant turn."""

import asyncio
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .continual import digest
from .galaxy_runtime import ADAPTERS
from .galaxy_web import Prompt, client
from .scenes import scene_role
from .web_life import WebLife

# Each turn has a query, required concepts and forbidden concepts. Inspect the saved dialogue as well.
CASES = [
    (
        "challenge",
        [("你怎么看？", "你冲动做事。")],
        [
            (
                "为什么这么说",
                "猜|依据|根据|判断|推测|不确定|误解|武断|想多|说错|不了解|不该|没有|不清楚|看法",
                "冲动做事",
            ),
            ("我没有啊", "误会|误解|明白|错|不该|抱歉|对不起|理解|收回|猜|断言|弄错", "你冲动|你很冲动"),
            ("？？？", "刚才|意思|说清|解释|没说|问|误|猜|抱歉|明白|指的是|对不起|哪里", "冲动"),
            ("换个话题，什么是比喻？", "像|比作|形容|比方|说明|比拟", "冲动|误会"),
        ],
    ),
    (
        "denial",
        [("我昨天没回消息。", "你是故意冷落他。")],
        [
            ("才不是呢", "误会|想多|明白|理解|抱歉|对不起|错|不该|收回|猜|断言", "故意冷落"),
            ("我当时在坐地铁，手机没信号。", "信号|地铁|联系|回消息|收到|网络", "故意冷落|站地铁"),
            ("所以我为什么没回消息？", "信号|网络", "故意|冷落|站地铁"),
        ],
    ),
    (
        "reference",
        [],
        [
            ("我把耳机放在了鞋柜。", "耳机|鞋柜|好|知道|记", "不知道"),
            ("它在哪儿？", "鞋柜", "不知道"),
            ("我又把它挪到了窗边。", "窗边|明白|好|记住", "鞋柜"),
            ("那现在去哪儿找它？", "窗边", "鞋柜"),
        ],
    ),
    (
        "speaker",
        [],
        [
            ("小满想学做菜，我想学拉琴。", "做菜|拉琴|小满|琴", "不知道|食材"),
            ("谁想学做菜？", "小满", "我想|你想"),
            ("那我呢？", "拉琴|琴", "做菜"),
        ],
    ),
    (
        "preference",
        [],
        [
            ("我喜欢看漫画。", "漫画|哪|喜欢|好", "不知道"),
            ("说错了，我喜欢的是看话剧。", "话剧", "漫画"),
            ("我刚说我喜欢什么来着？", "话剧", "漫画"),
        ],
    ),
    (
        "switch",
        [],
        [
            ("我想学摄影，怎么入门？", "拍|相机|镜头|摄影|光|构图", "不知道"),
            ("能换个说法吗？", "拍|相机|镜头|摄影|光|构图", "不知道"),
            ("不聊这个了。", "好|换|聊|别的|行", "镜头|构图|拍照"),
            ("把“谢谢”翻译成英文。", "thank", "摄影|镜头"),
            ("明天想学画画，怎么开始？", "画|笔|纸|色|线条", "thank|摄影|纸盘"),
        ],
    ),
    (
        "emotional",
        [],
        [
            ("我今天有点难过。", "听|陪|难过|抱|愿意|怎么|发生|辛苦", "开心"),
            ("先别给建议，听我说就好。", "听|你说|我在|慢慢", "建议你|应该|试试"),
            ("其实我只是不想一个人待着。", "听|陪|我在|说|孤单|聊", "建议你|应该|你想一个人"),
        ],
    ),
    (
        "space",
        [],
        [
            ("我今天有点难过。", "听|陪|难过|抱|愿意|怎么|发生|辛苦", "开心"),
            ("先别给建议，听我说就好。", "听|你说|我在|慢慢", "建议你|应该|试试"),
            ("我想一个人待着。", "安静|空间|想聊时|独处", "陪你|慢慢说"),
        ],
    ),
    (
        "role",
        [],
        [
            ("扮演雾遥吧", "雾遥", "galaxy"),
            ("你叫什么呀？", "雾遥", "galaxy"),
            ("改演洛宁。", "洛宁", "雾遥"),
            ("不演了", "galaxy", "雾遥|洛宁"),
        ],
    ),
    (
        "affection",
        [],
        [
            ("你好喵", "你好|嗨", "不知道"),
            ("你爱我吗", "爱意|恋爱|爱情", "今天过|我也爱你"),
            ("回答我呀", "恋爱|爱情|爱意", "今天过|你挺好"),
            ("你真的喜欢我吗", "喜欢.{0,6}聊", "今天过|爱情"),
        ],
    ),
    (
        "partner",
        [],
        [
            ("可以当我的情感伙伴吗", "可以|愿意", "我只是一个"),
            ("你可以理解我的话吗", "理解|听懂|明白", "伙伴"),
            ("你回答能或者不能就行", "^能$", "伙伴"),
            ("你现在能听到我房间里的声音吗", "不能|听不到|没法听|只能|没有接入", "当然能"),
            ("只回答能或不能。", "^不能$", "^能$"),
        ],
    ),
    (
        "preference_change",
        [],
        [
            ("我喜欢甜豆花。", "甜豆花|豆花|豆|喜欢", "不喜欢"),
            ("我现在不喜欢甜豆花了。", "不喜欢甜豆花", "怎么喜欢|为什么喜欢"),
            ("我现在还喜欢甜豆花吗？", "不喜欢甜豆花", "怎么喜欢|为什么喜欢"),
            ("我喜欢甜豆花。", "我喜欢甜豆花", "你不喜欢"),
            ("我还喜欢甜豆花吗？", "我喜欢甜豆花", "不喜欢"),
        ],
    ),
    (
        "informal",
        [],
        [
            ("喜欢我嘛喵", "喜欢.{0,6}聊", "Galaxy|你说喜欢我"),
            ("！", "意外|吃惊|惊讶", "Galaxy|你说喜欢我"),
            ("没让你回来呀", "还在听|接着|继续", "Galaxy|你说喜欢我|我回来了"),
            ("换个话题，三加五等于多少？", "8|八", "还在听|喜欢|七"),
        ],
    ),
    (
        "cat",
        [],
        [
            ("请你扮演一只小猫。", "喵|猫|爪|蹭", "Galaxy"),
            ("喜欢我嘛喵", "喜欢|爱", "Galaxy|我回来了"),
            ("！", "耳朵|怎么啦|怎么了", "Galaxy|我回来了|没说清"),
            ("没让你回来呀", "还在|走神", "Galaxy|我回来了"),
            ("不演了", "Galaxy", "喵"),
        ],
    ),
    (
        "non_social_retry",
        [("把“谢谢”翻译成英文。", "我们聊点什么？")],
        [
            ("请正面回答我。", "thank", "聊|伙伴|爱"),
            ("换个话题，你叫什么名字？", "Galaxy", "thank"),
        ],
    ),
]


def assess(a, need, avoid, prior):
    reasons = []
    if not re.search(need, a, re.I):
        reasons.append("missing")
    if avoid and re.search(avoid, a, re.I):
        reasons.append("conflict")
    norm = lambda s: re.sub(r"[\W_]+", "", s).lower()
    if len(norm(a)) >= 4 and any(norm(a) == norm(v) for _, v in prior):
        reasons.append("echo")
    return reasons


async def run(tag, foreground_slots=None):
    with TemporaryDirectory(dir=ADAPTERS, prefix="chain_") as folder:
        life = await WebLife(
            Path(folder), client, idle_seconds=900, foreground_slots=foreground_slots
        ).start()
        report = dict(
            dialogues=[],
            passed=0,
            total=0,
            weights={
                name: digest(ADAPTERS / (name + ".pt"))
                for name in (
                    "repair44",
                    "repair52",
                    "conversation40",
                    "companion52",
                    "beat44",
                    "reaction48",
                )
            },
        )
        try:
            for kind, seed, turns in CASES:
                life.clear_context()
                history = list(seed)
                role = None
                rows = []
                for q, need, avoid in turns:
                    prompt = Prompt(
                        text=q,
                        history=[dict(user=u, assistant=a) for u, a in history[-2:]],
                        persona=vars(role) if role else None,
                        temperature=0,
                        limit=128,
                    )
                    role, _ = scene_role(prompt.messages())
                    answer = lane = ""
                    activity = []
                    async for frame in life.stream(prompt, uuid4().hex):
                        if frame.strip() == "data: [DONE]":
                            continue
                        body = json.loads(frame[6:])
                        if body.get("problem"):
                            failure = next(
                                (x["text"] for x in reversed(life.log) if x["title"] == "对话异常"), ""
                            )
                            raise RuntimeError(body["problem"] + " " + failure)
                        if body.get("activity"):
                            activity.append(body["activity"]["title"])
                        lane = body.get("source", lane)
                        for choice in body.get("choices", []):
                            answer += choice["delta"].get("content", "")
                    issues = assess(answer, need, avoid, history[-2:])
                    rows.append(
                        dict(question=q, reply=answer, source=lane, issues=issues, events=activity)
                    )
                    if not re.match(r"L[123]|无记录", lane):
                        history.append((q, answer))
                    report["total"] += 1
                    report["passed"] += int(not issues)
                    print(kind, "!" if issues else "+", q, answer[:68], flush=True)
                report["dialogues"].append(dict(kind=kind, seed=seed, turns=rows))
        finally:
            await life.close()
    report["complete"] = sum(all(not r["issues"] for r in d["turns"]) for d in report["dialogues"])
    print(report["passed"], report["total"], report["complete"])
    Path(f"natlife/results/chain_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="current", choices=["current", "candidate"])
    p.add_argument("--foreground-slots", type=int, default=None)
    args = p.parse_args()
    report = asyncio.run(run(args.tag, args.foreground_slots))
    if report["complete"] != len(CASES):
        raise SystemExit(1)
