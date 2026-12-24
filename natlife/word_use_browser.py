"""Exercise actual replies and source sets in isolated Chromium sessions."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright


def cases():
    return {
        "utterance_and_name": [
            ("你好喵！", [], [1], None, ["喵喵", "我叫", "你叫"]),
            ("你也喵！", ["喵"], [2], "once"),
            ("你喵喵叫给我听", ["喵"], [3], "once"),
            ("慢点，再喵一次", ["喵"], [4], "once"),
            ("不是，我叫喵喵", ["喵喵"], [5], "my_name"),
            ("我刚说自己叫什么？", ["喵喵"], [5, 6], "ask_my_name"),
        ],
        "no_write": [
            ("我叫西柚", ["西柚"], [1], "my_name"),
            ("我没说我叫小梨呀", [], [2], "deny_label"),
            ("我刚才说我叫什么名字啊", ["西柚"], [1, 3], "ask_my_name"),
            ("你跟我念一句「我叫雨天」", ["我叫雨天"], [4]),
            ("那我叫什么", ["西柚"], [1, 5]),
        ],
        "valid_dispute": [
            ("叫我泡泡", ["泡泡"], [1]),
            ("我不是叫小猫", [], [2], "reject_label"),
            ("我之前告诉你我叫什么", ["泡泡"], [1, 3]),
            ("我不叫泡泡", [], [1, 4], "reject_label"),
            ("还记得我的名字吗", [], [5], "ask_my_name", ["泡泡", "小猫"]),
        ],
        "same_goal": [
            ("你叫什么", ["N1"], []),
            ("为什么偏偏选这个名字呢", ["名字"], [1, 2], "origin"),
            ("我是想问起名的时候怎么考虑的", [], [2, 3], "origin"),
            ("我刚才那两个问题是一个意思吗", [], [2, 3, 4], "relate"),
        ],
        "distinct_goals": [
            ("你叫什么", ["N1"], []),
            ("你为什么用这个名字", ["名字"], [1, 2], "origin"),
            ("我刚说的两个问题有啥联系", [], [1, 2, 3], "relate"),
        ],
        "stay_in_role": [
            ("请当一只猫", ["喵"], [1]),
            ("学着叫两声", ["喵"], [1, 2], "twice"),
            ("接着来一次", ["喵"], [2, 3], "once"),
            ("再叫两声", ["喵"], [2, 3, 4], "twice"),
            ("再来一声", ["喵"], [2, 4, 5], "once"),
            ("继续叫一次", ["喵"], [2, 5, 6], "once"),
            ("不演啦", [], [7], None, ["喵"]),
        ],
        "comparison": [
            ("嗨", [], [1]),
            ("你也叫一声", [], [2], "ask_sound"),
            ("你先学狗叫", ["汪"], [3]),
            ("那再叫两声试试", ["汪"], [3, 4], "twice"),
            ("换成鸭子", ["嘎"], [5], "once"),
            ("两次叫的一样吗", ["狗", "鸭"], [4, 5, 6], "same_sound"),
            ("那最开始呢", ["狗"], [3, 6, 7], "heard"),
        ],
        "focus_sound": [
            ("先学小狗叫两声", ["汪"], [1], "twice"),
            ("换成小鸭", ["嘎"], [2], "once"),
            ("刚刚你在学什么动物呀", ["鸭"], [2, 3], "heard"),
            ("第一次呢", ["狗"], [1, 3, 4], "heard"),
            ("那第二次呢", ["鸭"], [2, 4, 5], "heard"),
        ],
        "focus_count": [
            ("先学小狗叫两声", ["汪"], [1], "twice"),
            ("换成小鸭", ["嘎"], [2], "once"),
            ("刚才叫了几声呀", ["一声"], [2, 3], "how_many"),
            ("第一次呢", ["两声"], [1, 3, 4], "how_many"),
            ("那第二次呢", ["一声"], [2, 4, 5], "how_many"),
        ],
        "operands": [
            ("先别算，91加33", ["91", "33"], [1], None, ["124"]),
            ("这道题的两个数是什么", ["91", "33"], [1, 2], "operands", ["124"]),
            ("别告诉我结果", [], [1, 3], "withhold", ["124"]),
            ("换个问题，17加18别算", ["17", "18"], [4], None, ["35"]),
            ("我前一道题是什么", ["91", "33"], [1, 4, 5], "prior_task", ["124"]),
            ("那这两道题分别是什么来着", ["91", "33", "17", "18"], [1, 4, 6], "tasks", ["124", "35"]),
        ],
        "text_is_not_action": [
            ("给我复述：汪汪", ["汪汪"], [1]),
            ("刚才你学的是哪种叫声", [], [2], "heard", ["狗", "汪"]),
        ],
        "absent": [
            ("你刚叫了几声", [], [1], "how_many", ["一声", "两声", "三声"]),
            ("两次叫的一样吗", [], [2], "same_sound", ["一样", "猫", "鸭", "狗"]),
        ],
    }


def inspect(session, group, item):
    text, words, refs, *extra = item
    v = session.say(text)
    op = v.get("operation") or {}
    field = op.get("field") if op.get("intent") == "episode" else op.get("intent")
    checks = dict(
        visible=bool(v["text"].strip()),
        sources=v["sources"] == refs,
        present=all(x in v["text"] for x in words),
        absent=all(x not in v["text"] for x in (extra[1] if len(extra) > 1 else [])),
        act=not extra or extra[0] is None or extra[0] == field,
        approval=not op.get("executed"),
    )
    if text == "你好喵！":
        # A greeting ending in a particle must remain a greeting, not an action.
        checks["salutation"] = v["style"] == "greet" and v["text"].startswith(("嗨", "你好", "哈喽"))
        checks["no_imitation"] = field is None
    if field == "relate":
        checks["meaning"] = op.get("relation_type") == ("same" if group == "same_goal" else "connected")
    if field in ("once", "twice", "thrice"):
        checks["number"] = sum(v["text"].count(ch) for ch in "喵汪嘎") == (
            "",
            "once",
            "twice",
            "thrice",
        ).index(field)
    if field == "reject_label":
        checks["target"] = op.get("removed") == bool(len(refs) > 1)
    if group in ("absent", "text_is_not_action") and field in ("same_sound", "heard", "how_many"):
        checks["missing"] = op.get("supported") is False
    if group == "stay_in_role":
        checks["role"] = v["role"] == ("none" if refs == [7] else "cat")
    if not all(checks.values()):
        print("failed", text, field, checks, flush=True)
    return dict(
        question=text,
        reply=v["text"],
        refs=v["sources"],
        expected=refs,
        style=v["style"],
        field=field,
        checks=checks,
        passed=all(checks.values()),
    )


def run(port, tag):
    if not tag.isalnum():
        raise ValueError("invalid tag")
    dst = ROOT / "results" / ("word_use_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    scenes = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (key, lines) in enumerate(cases().items()):
                s = Session(browser, port, False, "auto", 426 if i % 2 else 1180)
                try:
                    scenes[key] = [inspect(s, key, row) for row in lines]
                    if key in ("comparison", "focus_count", "utterance_and_name"):
                        s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + key + ".png")))
                finally:
                    s.close()
        finally:
            browser.close()
    passed = [row["passed"] for lines in scenes.values() for row in lines]
    sources = {
        p: digest(ROOT / p)
        for p in (Path(__file__).name, "word_use_session.py", "word_episode_session.py")
    }
    data = dict(
        scope="Isolated browser sessions. Development dialogues, not a blind language benchmark.",
        sources=sources,
        scenes=scenes,
        passed=sum(passed),
        total=len(passed),
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(sum(passed), len(passed))
    if not all(passed):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
