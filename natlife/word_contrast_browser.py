"""Browser crossovers: a negated action, a different request, and role change."""

import argparse
import json
from pathlib import Path

from .word_gesture_browser import ROOT, Session, digest, inspect, sync_playwright


def conversations():
    role = "请扮演一只小猫", dict(role="cat")

    def event(t, topic, who, refs):
        return t, dict(
            intent="gesture",
            move="act",
            contact=topic,
            initiator=who,
            scene_only=True,
            performed=False,
            refs=refs,
        )

    def recall(t, topic, who, source, turn, move="recall"):
        return t, dict(
            intent="gesture",
            move=move,
            contact=topic,
            initiator=who,
            origin=source,
            refs=[1, source, turn] if source else [1, turn],
        )

    return dict(
        exchange=[
            role,
            ("今天我过得有点糟", dict(style="sad")),
            event("猫猫先别急着说教，抱抱我就行", "hug", "actor", [1, 3]),
            event("好，现在换我搂着你", "hug", "user", [1, 4]),
            recall("刚才咱俩谁抱着谁？", "hug", "user", 4, 5),
            ("现在别演猫了", dict(role="none")),
            ("我刚才说今天过得如何？", dict(style="affective", refs=[2])),
        ],
        alternatives=[
            role,
            event("给你摸摸耳朵呀", "touch", "user", [1, 2]),
            event("你会怎么鼓励我呢", "praise", "actor", [1, 3]),
            event("我捡起地上的小纸团给你一扔", "toy", "user", [1, 4]),
            recall("别谈玩具了，刚才我有没有摸过你？", "touch", "user", 2, 5),
            recall("好，那回到摸头的事儿", "touch", "user", 2, 6, "refocus"),
            recall("刚才是谁夸谁", "praise", "actor", 3, 7),
        ],
        listening=[
            role,
            ("先听我说，不用给意见", dict(move="listen")),
            event("你不要抱我，这回我来抱你", "hug", "user", [1, 3]),
            recall("刚才我和你是谁搂着谁", "hug", "user", 3, 4),
            ("复述：不要夸我，摸摸我", dict(exact="不要夸我，摸摸我", no_scene=True)),
            recall("刚刚谁摸谁", "touch", "none", 0, 6),
            ("不要再告诉我该怎么办，安静陪着就好", dict(move="listen")),
            ("别演了", dict(role="none")),
        ],
        change=[
            role,
            event("我没有叫你安慰我呀，抱抱我就好", "hug", "actor", [1, 2]),
            recall("刚才是你抱着我吗", "hug", "actor", 2, 3),
            ("好，反过来吧", dict(move="reverse", initiator="user", contact="hug", refs=[1, 2, 3, 4])),
            ("别再抱我啦，你就听着吧", dict(move="listen")),
            recall("刚才谁抱的谁？", "hug", "user", 4, 6),
        ],
        actor=[
            role,
            event("先不要摸我，来夸我一下吧", "praise", "actor", [1, 2]),
            event("不用表扬我啦，还是我来安慰你吧", "comfort", "user", [1, 3]),
            recall("刚才是谁在夸谁", "praise", "actor", 2, 4),
            recall("之前我们俩是谁哄谁？", "comfort", "user", 3, 5),
        ],
        passive=[
            role,
            event("你先抱抱我，不用夸我啦", "hug", "actor", [1, 2]),
            ("先别再抱我了", dict(move="stop")),
            ("复述：别急着讲道理，先抱我。", dict(exact="别急着讲道理，先抱我。", no_scene=True)),
            recall("是你抱我还是我抱你", "hug", "actor", 2, 5),
            ("换个话题", dict(no_scene=True)),
        ],
    )


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("word_contrast_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    scenes = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (name, questions) in enumerate(conversations().items()):
                session = Session(browser, port, False, "auto", 420 if i % 2 else 1180)
                try:
                    scenes[name] = inspect(session, questions)
                    # A step event arrives before the browser has finished scrolling.
                    session.page.wait_for_function(
                        """() => {
                        const log = document.querySelector('#log');
                        const last = log.querySelector('article.bubble:last-of-type');
                        return last && log.scrollHeight - log.clientHeight - log.scrollTop < 2 &&
                               last.getBoundingClientRect().bottom <= log.getBoundingClientRect().bottom + 1;
                        }""",
                        timeout=3500,
                    )
                    if name in ("listening", "exchange"):
                        session.page.screenshot(
                            path=str(ROOT / "adapters" / (tag + "_" + name + ".png"))
                        )
                finally:
                    session.close()
        finally:
            browser.close()
    flags = [t["passed"] for s in scenes.values() for t in s]
    names = (
        "word_gesture_browser.py",
        "word_contrast.py",
        "word_gesture_session.py",
        "word_exchange_session.py",
        "word_use_session.py",
        "joint_session.py",
        Path(__file__).name,
    )
    report = dict(
        scenes=scenes,
        sources={s: digest(ROOT / s) for s in names},
        passed=sum(flags),
        total=len(flags),
        scope="Isolated browser turns including previously explored prompts. Compares actions, actor, scene status and source list. Wording requires separate review.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(sum(flags), len(flags))
    if not all(flags):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", required=True)
    run(**vars(parser.parse_args()))
