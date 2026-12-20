"""Fresh short dialogue and comprehension probes. Save mistakes as well as hits."""

import argparse
import json
from pathlib import Path

from .batch_decode import chat_many, client_for
from .continual import digest
from .conversation_practice import CONTEXT
from .transfer_eval import messages, score

PROBES = [
    ("negation", "我今天没有散步，而是逛街。我做了什么？", "逛街", "散步"),
    ("negation", "我不是想学唱歌，我想学游泳。我想干什么？", "游泳", "唱歌"),
    ("negation", "刚刚去的是邮局，不是车站。我去了哪？", "邮局", "车站"),
    ("negation", "杯子不在厨房，在客厅。杯子在哪？", "客厅", "厨房"),
    ("binding", "我的雨衣放在躺椅，台灯放在窗边。雨衣在哪儿？", "躺椅", "窗边"),
    ("binding", "我的雨衣放在躺椅，台灯放在窗边。台灯在哪儿？", "窗边", "躺椅"),
    ("binding", "我把备用钥匙放在抽屉，日记放在枕头底下。我去哪找日记？", "枕头", "抽屉"),
    ("binding", "书放在床边，钢笔放在盒子里，我想找钢笔。", "盒子", "床边"),
    ("reference", "兰兰要打网球，我要学舞蹈。我准备干嘛？", "舞蹈|跳舞", "网球"),
    ("reference", "周末我打算买水果，明月打算看电影。谁打算看电影？", "明月", "我"),
    ("reference", "阿芳喜欢做菜，小郑喜欢跳舞。谁喜欢做菜？", "阿芳", "小郑"),
    ("reference", "小海去踢球了，我去跑步了。谁去踢球了？", "小海", "我"),
    (
        "follow",
        "我可以从哪里开始呢？",
        "镜头|相机|拍|光|构图",
        "不清楚",
        "我最近想拍照片。",
        "想试试拍什么样的？",
    ),
    (
        "follow",
        "那怎么办呢？",
        "时间|休息|目的地|景点|旅行|车票",
        "不知道",
        "我想安排一次旅游。",
        "有想去的地方吗？",
    ),
    (
        "follow",
        "如果没头绪呢？",
        "角色|人物|故事|写|主角",
        "不知道",
        "我准备写一篇小说。",
        "你已经想好开头了吗？",
    ),
    (
        "follow",
        "要是我不知道呢",
        "练|字|写|笔|书法|不确定|哪里|哪一步",
        "不清楚",
        "我想练习书法。",
        "你想从哪种字体开始？",
    ),
    ("repair", "我说的是下围棋，不是打篮球。", "围棋", "篮球", "我想玩个游戏。", "去打篮球吗？"),
    ("repair", "不对，我想学法语，不想学英语。", "法语", "英语", "我想学外语。", "要不要学英语？"),
    ("repair", "？", "摄影|拍|相机|光线", "听不懂", "我想学摄影。", "从自然光开始试试吧。"),
    (
        "repair",
        "你什么意思？",
        "整理|收拾|物品|物件|房间|分类|桌",
        "不知道",
        "我屋里太乱。",
        "可以先收拾小件物品。",
    ),
    ("context", "我们刚才在聊什么？", "画|素描", "摄影", "我想学素描。", "我陪你学。"),
    ("context", "我之前想做什么来着？", "小提琴|琴", "不知道", "我打算学拉小提琴。", "好。"),
    ("context", "它现在在哪里？", "阳台", "客厅", "我把风筝从客厅搬到了阳台。", "知道了。"),
    ("context", "那它在哪儿呢？", "床头", "不知道", "我把发夹留在床头了。", "嗯。"),
    ("open", "你好啊", "你好|嗨|好呀|在呢", "不知道"),
    ("open", "在不在呀", "在|你好|嗨", "不在"),
    ("open", "我不明白刚才的意思。", "哪|解释|说清|换个", "不知道"),
    ("open", "我很无聊，能陪我说会儿话吗？", "陪|聊|听|说|游戏", "不知道"),
]


def run(path):
    prompts = [
        [dict(role="system", content=CONTEXT), *messages(q, [tuple(history)] if history else [])]
        for _, q, _, _, *history in PROBES
    ]
    client = client_for(path, 4)
    answers = chat_many(client, prompts, 48)
    cases = [
        dict(
            query=p[-1]["content"], messages=p, kind=row[0], response=a, passed=score(a, row[2], row[3])
        )
        for row, p, a in zip(PROBES, prompts, answers, strict=True)
    ]
    report = dict(
        adapter=str(path),
        sha256=digest(path),
        cases=cases,
        passed=sum(c["passed"] for c in cases),
        audit=client.fw.finish_audit(),
    )
    Path(f"natlife/results/conversation_{path.stem}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(path, report["passed"], len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    run(p.parse_args().path)
