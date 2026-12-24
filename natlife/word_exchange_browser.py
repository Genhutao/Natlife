"""Isolated real web conversations with quoted, performed and repeated moves."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright


def conversations():
    return {
        "repair": [
            ("请扮演一只小猫", dict(role="cat")),
            ("喵喵喵", dict(role="cat", intent="join", cue="play", refs=[1, 2])),
            ("喵！", dict(role="cat", intent="join", cue="play", refs=[1, 2, 3])),
            ("不要一直重复一句话嘛", dict(role="cat", intent="repair", cue="repair", refs=[1, 2, 3, 4])),
            ("喵！", dict(role="cat", intent="join", cue="play", refs=[1, 2, 3, 4, 5])),
            ("不演了", dict(role="none")),
        ],
        "sustained": [("先扮演小猫", dict(role="cat"))]
        + [("喵！", dict(role="cat", intent="join", cue="play")) for _ in range(8)],
        "example": [
            ("复述：汪汪", dict(style="verbatim", exact="汪汪", refs=[1])),
            ("刚才你学的是哪种叫声", dict(field="heard", supported=False, refs=[2])),
            (
                "那你真学一声",
                dict(referent="quote", example_turn=1, sound="bark", intent="once", refs=[1, 3]),
            ),
            ("刚才学了几声", dict(field="how_many", has="一声", refs=[3, 4], supported=True)),
            ("你学的声音是啥", dict(field="heard", has="狗", refs=[3, 5], supported=True)),
        ],
        "opposite": [
            ("学狗叫一声", dict(sound="bark", intent="once", refs=[1])),
            ("复述：嘎嘎", dict(style="verbatim", exact="嘎嘎", refs=[2])),
            (
                "你模仿一下刚刚念出来的那个声音",
                dict(referent="quote", example_turn=2, sound="quack", intent="once", refs=[2, 3]),
            ),
            ("两次叫的一样吗", dict(field="same_sound", equal=False, refs=[1, 3, 4])),
            (
                "再学两下之前叫的那个声音",
                dict(referent="action", sound="quack", intent="twice", refs=[3, 4, 5]),
            ),
            ("刚才模仿的是什么动物", dict(field="heard", has="鸭", refs=[5, 6])),
        ],
        "select_performed": [
            ("学狗叫一声", dict(sound="bark", intent="once", refs=[1])),
            ("复述：嘎嘎", dict(style="verbatim", exact="嘎嘎", refs=[2])),
            (
                "按你之前模仿的声音再来两声",
                dict(referent="action", sound="bark", intent="twice", refs=[1, 3]),
            ),
            ("刚才模仿的是什么动物", dict(field="heard", has="狗", refs=[3, 4])),
        ],
        "other": [
            ("复述：我叫汪汪", dict(style="verbatim", exact="我叫汪汪", refs=[1])),
            ("那你真学一声", dict(intent="ask_sound", refs=[2])),
            ("我叫喵喵", dict(intent="my_name", has="喵喵", refs=[3])),
            ("我刚说自己叫什么？", dict(has="喵喵", refs=[3, 4])),
            ("请你复述：不要一直重复一句话嘛", dict(exact="不要一直重复一句话嘛", refs=[5])),
        ],
        "control": [
            ("扮演小猫吧", dict(role="cat")),
            ("复述：汪汪", dict(exact="汪汪")),
            ("你自己来学两声", dict(sound="bark", referent="quote", intent="twice", refs=[2, 3])),
            ("刚才叫了几声", dict(field="how_many", has="两声", refs=[3, 4])),
            ("不演了", dict(role="none")),
            ("那你真学一声", dict(intent="ask_sound", refs=[6])),
        ],
    }


def inspect(session, case):
    rows = []
    for text, expected in case:
        r = session.say(text)
        op = r.get("operation") or {}
        fields = dict(op, role=r["role"], style=r["style"], refs=r["sources"], exact=r["text"])
        checks = {
            k: (v in r["text"] if k == "has" else k in fields and fields[k] == v)
            for k, v in expected.items()
        }
        checks["visible"] = bool(r["text"]) and session.page.locator("#mindLine").is_visible()
        if op.get("intent") == "join":
            prior = [r for r in rows[-4:] if r.get("motion") and r["intent"] == "join"]
            checks["different"] = all(
                p["reply"] != r["text"] and p["motion"] != op["motion"] for p in prior
            )
            checks["evidence"] = bool((r.get("deliberation") or {}).get("summary"))
        if op.get("intent") in ("once", "twice"):
            checks["sound_units"] = "".join(t for t in r["text"] if t in "嘎喵汪") == {
                "bark": "汪",
                "quack": "嘎",
            }[expected["sound"]] * (1 if expected["intent"] == "once" else 2)
        if not all(checks.values()):
            print("failed", text, checks, flush=True)
        rows.append(
            dict(
                question=text,
                reply=r["text"],
                sources=r["sources"],
                expected=expected,
                intent=op.get("intent"),
                motion=op.get("motion"),
                state=op.get("affect_state"),
                checks=checks,
                passed=all(checks.values()),
            )
        )
    return rows


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("word_exchange_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    cases = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (name, case) in enumerate(conversations().items()):
                s = Session(browser, port, False, "auto", 426 if i % 2 else 1180)
                try:
                    cases[name] = inspect(s, case)
                    # A step event arrives before the browser has finished scrolling.
                    s.page.wait_for_function(
                        """() => {
                        const log = document.querySelector('#log');
                        const last = log.querySelector('article.bubble:last-of-type');
                        return last && log.scrollHeight - log.clientHeight - log.scrollTop < 2 &&
                               last.getBoundingClientRect().bottom <= log.getBoundingClientRect().bottom + 1;
                        }""",
                        timeout=3500,
                    )
                    if name in ("repair", "sustained", "example"):
                        s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + name + ".png")))
                finally:
                    s.close()
        finally:
            browser.close()
    flags = [v["passed"] for rows in cases.values() for v in rows]
    sources = {
        k: digest(ROOT / k)
        for k in (
            Path(__file__).name,
            "word_exchange_session.py",
            "word_acting.py",
            "word_use_session.py",
            "joint_session.py",
        )
    }
    data = dict(
        scope="Scripted isolated web conversations. Checks movement and wording in the preceding four turns; does not measure unlimited novelty.",
        scenes=cases,
        passed=sum(flags),
        total=len(flags),
        sources=sources,
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(sum(flags), len(flags))
    if not all(flags):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", required=True)
    run(**vars(parser.parse_args()))
