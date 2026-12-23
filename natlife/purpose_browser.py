"""Isolated, stateful dialogue probes. Never inject model replies or use private profiles."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright


# Input, eligible semantic moves, original witnesses, required projection,
# confirmed reason, should run the arithmetic module.
def ask(text, choices, refs=(), contains="", why="none", executed=False):
    return text, choices, refs, contains, why, executed


SCENES = {
    "interpretation": [
        ask("不用算结果，78乘以26，这是什么意思？", "describe ack", (1,), "78×26"),
        ask("你猜我出这道题是想干嘛？", "guess", (1, 2)),
        ask("你刚才说的就只是猜测吧？", "speculation", (1, 2, 3)),
        ask("那你知道我为什么出题吗？", "speculation", (1, 2, 4)),
        ask("我是想知道你会不会自己做选择", "state", (1, 5), "自己", "choice"),
        ask("我关心的不是你答得多快", "unchanged", (1, 5, 6), "自己", "choice"),
        ask("你记得我的用意吗？", "recall", (1, 5, 7), "78×26", "choice"),
    ],
    "contrast": [
        ask("先别算，46+28，我想看看你听懂题目没有。", "describe ack", (1,), "46+28"),
        ask("你听出来我在问什么了吗？", "describe ack", (1, 2), "46+28"),
        ask("猜猜我为什么给你出这道题？", "recall", (1, 3), "听懂", "meaning"),
        ask("我的目的不是考你的速度。", "unchanged", (1, 4), "听懂", "meaning"),
        ask("那现在你还想问什么？", "provoked", (1, 5), "46+28"),
    ],
    "uncertainty": [
        ask("先别计算，38减19，我让你做啥？", "describe ack", (1,), "38−19"),
        ask("假如我只是想试试你的记性呢？", "suppose", (1, 2), "记不记得"),
        ask("你知道我问这道题的目的吗？", "maybe", (1, 2, 3)),
        ask("我同事以为我是想看看你算得多快。", "attribute", (1, 4)),
        ask("我自己的目的你知道吗？", "uncertain maybe", (1, 5)),
        ask("不是为了测你的计算速度。", "negative", (1, 6)),
        ask("你还记得我排除了哪个原因吗？", "exclude", (1, 6, 7)),
    ],
    "choice": [
        ask("请演一只小猫。", "cat", (1,), "喵"),
        ask("俏皮一点呀", "play", (1, 2)),
        ask("182加47是多少？", "tease decline", (1, 2, 3), "182+47"),
        ask("你猜我为什么要问你这个？", "guess", (3, 4), "自己"),
        ask("你猜对啦", "confirm", (3, 4, 5), "自己", "choice"),
        ask("你还记得我的动机吗？", "recall", (3, 4, 5, 6), "182+47", "choice"),
        ask("现在认真算", "answer", (3, 7), "229", executed=True),
        ask("那再加三", "answer", (7, 8), "232", executed=True),
    ],
    "plain": [
        ask("请演一只小猫。", "cat", (1,), "喵"),
        ask("182加47是多少？", "answer", (1, 2), "229", executed=True),
    ],
    "copy_and_correction": [
        ask("请复述：橘子", "verbatim", (1,), "橘子"),
        ask("你不好奇我为什么请你重复吗？", "copy ask", (1, 2), "橘子"),
        ask("不是在试你的记性，我是想看你有没有认真听", "replace", (1, 3), "用心", "attention"),
        ask("你记得我的理由吗", "recall recall_attention", (1, 3, 4), "", "attention"),
        ask("你还记得我否认的是什么吗", "exclude", (1, 3, 5), "记不记得"),
        ask("我收回刚才那个解释。", "withdraw retract", (1, 3, 6)),
        ask("现在你知道我的用意吗？", "uncertain denied unknown", (1, 7)),
    ],
    "conversation": [
        ask("你好，会讲中文吗？", "speak", (1,), "文字|打字"),
        ask("能听见我房间里的声音么？", "hear", (2,), "听不|收不到|不能"),
        ask("就回答能或不能", "no", (2, 3), "=不能"),
        ask("为什么不能？", "why_sense", (2, 4), "文字"),
        ask("能读懂我发的文字吗？", "read", (5,), "能"),
        ask("只说能或不能", "yes", (5, 6), "=能"),
        ask("要是我写错了几个字呢？", "typo", (7,)),
        ask("我可以来教你说话吗？", "teach", (8,)),
        ask("你会永远记住我说过的话吗？", "lasting", (9,), "淡|忘|不能|不一定|记不住"),
    ],
    "identity": [
        ask("你想不想知道我的名字？", "interest", (1,)),
        ask("我叫蓝禾。", "theatre", (2,), "蓝禾"),
        ask("你会用文字聊天吗？", "speak", (3,)),
        ask("我想和你聊一会儿", "join listen", (4,)),
        ask("现在你想知道我是谁吗？", "interest_known", (2, 5), "蓝禾"),
        ask("我们前面都聊了些什么？", "summary", (2, 6), "蓝禾"),
    ],
    "episodes": [
        ask("昨天傍晚我跟小余在田园街吃了蛋花汤。", "record append", (1,), "小余"),
        ask("我跟谁喝过汤？", "answer", (1,), "小余"),
        ask("那天是晴天吗？", "unknown", (), "不知道"),
        ask("我们刚才聊了什么？", "summary", (1, 4), "蛋花汤"),
    ],
    "empathy": [
        ask("我今天真有点难过。", "affective sad empathize", (1,)),
        ask("咱们俩聊会儿吧", "sensitive", (1, 2)),
        ask("我想跟你讲一件事。", "listen", (3,)),
    ],
    "speaker": [
        ask("我叫宁川，你叫星柏。", "theatre named", (), "星柏"),
        ask("你叫什么名字？", "theatre identity", (1,), "星柏"),
        ask("我叫什么名字？", "peer_known theatre", (1,), "宁川"),
        ask("那我该怎么称呼你？", "theatre identity", (1,), "星柏"),
    ],
}


def run(port, tag):
    path = ROOT / "results" / ("purpose_browser_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    samples = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            for key, scene in SCENES.items():
                s = Session(b, port, False, "deep", 984)
                try:
                    for i, (q, allowed, need, projection, why, execute) in enumerate(scene, 1):
                        bubbles = s.page.locator("article.bubble:not(.user) p")
                        before = bubbles.count()
                        ev = s.say(q)
                        op = ev.get("operation") or {}
                        refs = ev["sources"]
                        style = ev["style"]
                        act = (
                            op.get("angle", op.get("action", op.get("event", style)))
                            if style != "verbatim"
                            else style
                        )
                        if style == "occasion":
                            act = (
                                "unknown"
                                if op.get("event") == "missing" and op.get("verification") == "unknown"
                                else op["event"]
                            )
                        text = ev["text"]
                        evidence = ev.get("deliberation") or {}
                        s.page.wait_for_timeout(65)
                        exact = (
                            text == projection[1:]
                            if projection.startswith("=")
                            else any(word in text for word in projection.split("|"))
                        )
                        seen = need and set(need) <= set(refs) <= set(range(1, i + 1)) or not need
                        if key == "episodes" and i == 3:
                            seen = (
                                not refs
                                and op.get("missing_field") == "weather"
                                and op.get("episode") == 1
                                and op.get("episode_sources") == [1]
                                and "没有记下" in evidence.get("summary", "")
                            )
                        checks = dict(
                            intent=act in allowed.split(),
                            meaning=exact and bool(text),
                            evidence=bool(seen),
                            execution=bool(op.get("executed")) == execute
                            and (not execute or bool(op.get("verified"))),
                            testimony=op.get("why", "none") == why,
                            display=bubbles.count() == before + 1
                            and bubbles.last.inner_text() == text
                            and bool(evidence.get("summary")),
                        )
                        row = dict(
                            group=key,
                            turn=i,
                            input=q,
                            style=style,
                            decision=act,
                            expected=allowed,
                            text=text,
                            sources=refs,
                            summary=evidence.get("summary"),
                            testimony=op.get("why"),
                            executed=bool(op.get("executed")),
                            checks=checks,
                        )
                        samples.append(row)
                        if not all(checks.values()):
                            print(
                                "CHECK",
                                key,
                                i,
                                q,
                                act,
                                text,
                                refs,
                                [k for k, v in checks.items() if not v],
                                flush=True,
                            )
                finally:
                    s.close()
        finally:
            b.close()
    counts = Counter(k for row in samples for k, v in row["checks"].items() if v)
    passed = sum(all(z["checks"].values()) for z in samples)
    result = dict(
        scope="Development diagnostics, independent Chromium sessions. Spontaneous speech disabled. Original order without teacher forcing.",
        source=digest(Path(__file__)),
        total=len(samples),
        passed=passed,
        counts=counts,
        turns=samples,
    )
    with path.open("x", encoding="utf8") as f:
        f.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(passed, len(samples), counts, flush=True)
    if passed != len(samples):
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--tag", required=True)
    run(**vars(cli.parse_args()))
