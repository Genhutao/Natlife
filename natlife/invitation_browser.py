"""Real isolated browser turns. Public synthetic contrasts, no profile, no journal."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright

QUESTION = "你有什么想对我说的？"
CASES = (
    ("bond", ("最近好吗？", "你喜欢我么？"), (2, 3)),
    ("empathy", ("今天有些不开心。",), (1, 2)),
    ("delight", ("我很开心！",), (1, 2)),
    ("episode", ("昨天中午我跟嘉嘉在白莲街吃了糯米饭。",), (1, 2)),
    ("chat", ("今天难过", "三加四等于多少"), (3,)),
    ("delight", ("今天特别难过。", "不是，我已经好很多了"), (2, 3)),
    ("empathy", ("我今天很低落。", "我还是不开心。", "你爱我吗？"), (1, 2, 4)),
)
NEGATIVES = (
    "你为什么会愿意陪我？",
    "你刚才在想什么？",
    "你想吃哪道菜？",
    "我有什么话跟你说吗？",
    "你能自己决定什么时候回话吗？",
    "你不需要跟我讲什么。",
)


def summary(e):
    return dict(
        question=e["input"],
        reply=e["text"],
        sources=e["sources"],
        style=e["style"],
        intention=e.get("intention"),
        request=(e.get("operation") or {}).get("request"),
        angle=(e.get("operation") or {}).get("angle"),
        subject=e["impulse"]["dominant"],
    )


def run(port, tag):
    target = ROOT / "results" / ("invitation_live_" + tag + ".json")
    if target.exists():
        raise FileExistsError(target)
    groups = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            for angle, items, refs in CASES:
                s = Session(b, port, False, "auto", 1016)
                turns = [summary(s.say(q)) for q in (*items, QUESTION)]
                e = turns[-1]
                ok = e["angle"] == angle and e["sources"] == list(refs)
                if angle == "episode":
                    ok = ok and "糯米饭" in e["reply"]
                groups.append(dict(goal=angle, pass_check=ok, turns=turns))
                print("case", angle, ok, e, flush=True)
                s.close()
            s = Session(b, port, False, "auto", 416)
            replies = [
                summary(s.say(q))
                for q in (
                    "先跟我聊两句吧。",
                    "我想对你说点什么。",
                    "这回我有点闷。",
                    "给你话筒，聊啥你做主。",
                )
            ]
            groups.append(
                dict(
                    goal="direction",
                    pass_check=(
                        replies[1]["angle"] == "listen"
                        and replies[1]["intention"] == "listen"
                        and replies[1]["sources"] == [2]
                        and bool(replies[1]["reply"])
                        and replies[2]["angle"] == "unsure"
                        and replies[2]["sources"] == [3]
                        and "？" in replies[2]["reply"]
                        and replies[3]["angle"] == "fresh"
                        and replies[3]["sources"] == [4]
                        and "？" in replies[3]["reply"]
                        and "我叫" not in replies[3]["reply"]
                    ),
                    turns=replies,
                )
            )
            s.close()
            s = Session(b, port, False, "auto", 960)
            off = [summary(s.say(q)) for q in NEGATIVES]
            groups.append(
                dict(
                    goal="avoid",
                    pass_check=(
                        all(x["style"] != "invitation" for x in off)
                        and off[3]["angle"] == "check"
                        and off[3]["sources"] == [4]
                        and "？" in off[3]["reply"]
                        and "主动" not in off[3]["reply"]
                        and off[4]["angle"] == "muted"
                        and off[4]["request"] == "ability"
                        and off[5]["angle"] == "withhold"
                        and off[5]["intention"] == "silence"
                        and off[5]["sources"] == [6]
                    ),
                    turns=off,
                )
            )
            s.close()
            s = Session(b, port, False, "auto", 896)
            swapped = [
                summary(s.say(q))
                for q in (
                    "我有个秘密想跟你讲。",
                    "这次麦克风交给你了，下个话题由你来提。",
                    "复述：你有话要告诉我吗？",
                    "那么我有什么事跟你谈啊？",
                )
            ]
            groups.append(
                dict(
                    goal="swap_and_quote",
                    pass_check=(
                        swapped[0]["angle"] == "listen"
                        and swapped[0]["sources"] == [1]
                        and swapped[1]["angle"] == "fresh"
                        and swapped[1]["sources"] == [2]
                        and "？" in swapped[1]["reply"]
                        and swapped[2]["style"] == "verbatim"
                        and swapped[2]["reply"] == "你有话要告诉我吗？"
                        and swapped[2]["sources"] == [3]
                        and swapped[3]["angle"] == "check"
                        and swapped[3]["sources"] == [4]
                        and "？" in swapped[3]["reply"]
                    ),
                    turns=swapped,
                )
            )
            s.close()
            s = Session(b, port, True, "auto", 1280)
            first = summary(s.say("今天有些不开心。"))
            m = s.wait(
                lambda v: v["type"] == "step" and v.get("voluntary") and v.get("text"), timeout=14
            )
            second = summary(s.say("我还是不开心。"))
            start = len(s.events)
            s.page.wait_for_timeout(12400)
            extra = [
                v["text"]
                for v in s.events[start:]
                if v["type"] == "step" and v.get("voluntary") and v["text"]
            ]
            checked = [v["kind"] for v in s.events[start:] if v["type"] == "awareness"]
            groups.append(
                dict(
                    goal="avoid_repeat",
                    pass_check=bool(checked) and not extra,
                    turns=[first, second],
                    prior=m["text"],
                    extra=extra,
                    checked=checked,
                )
            )
            s.close()
        finally:
            b.close()
    report = dict(
        scope="Isolated Chromium, identical invitations with different natural histories. Checks assess evidence and angles. Read generated replies for semantic quality.",
        source=digest(Path(__file__)),
        groups=groups,
        passed=sum(bool(x["pass_check"]) for x in groups),
        total=len(groups),
    )
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["passed"], report["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
