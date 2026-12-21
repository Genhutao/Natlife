"""Inspect actual changes of speaker, time, mood and source in isolated Chromium pages."""

import argparse
import json
import re

from playwright.sync_api import sync_playwright

from .concept_train import ROOT

GROUPS = {
    "calendar": (
        "我有点孤独，听听就好",
        ("前面我的心情是啥呀", "孤单|孤独|说说话|陪着", 1),
        ("你自己现在什么感受", "陪|听|惦记|挂心|放慢", 1),
        "今天去面试，特别开心",
        ("我开头心情如何", "孤单|孤独|说说话|陪着", 1),
        ("后来我什么心情", "开心|高兴|很好", 4),
        1,
        ("昨日我的心情怎么样来着", "开心|高兴|很好", 4),
        ("我今儿感受怎么样", "没|不|提醒", 0),
        23,
        ("我最早是啥情绪", "没|不|提醒", 0),
    ),
    "roles": (
        "请你扮演一个叫初禾的角色",
        "我能请你先演一会吗",
        "不用扮演了",
        ("你上回演过谁来着", "初禾", 1),
        ("你是谁", "N1", None),
    ),
    "withdraw": (
        "我很生气",
        ("我没说自己生气啊", "收回|错|误|歉|会意|猜|明白", None),
        ("我方才的心情咋样", "没|不|提醒", 0),
        "我今天挺难过，先别出主意",
        "我表妹今天高兴得很。",
        ("我刚才是啥心情", "难过|低落|不太好|不好受", 4),
    ),
    "past_only": (
        "昨晚我心里没底，挺紧张的",
        ("我昨晚是什么情绪", "紧张|担心|踏实|不安", 1),
        ("那今天我的心情怎样", "没|不|提醒", 0),
    ),
    "absent": (
        ("你上次是什么角色", "不|没", 0),
        ("我的心情如何", "没|不|提醒", 0),
        "我同学说他最近很失落",
        ("我的心情如何", "没|不|提醒", 0),
    ),
}


def run(port, tag):
    if not re.fullmatch("n1_[a-z0-9_]+", tag):
        raise ValueError("bad output name")
    report = dict(tag=tag, ok=0, questions=0, groups={}, errors=[])
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (name, sequence) in enumerate(GROUPS.items()):
                page = browser.new_page(viewport=dict(width=(390 if i % 2 else 1250), height=850))
                page.on("pageerror", lambda e: report["errors"].append(str(e)))
                frames = []

                def watch(socket):
                    socket.on("framereceived", lambda x: frames.append(json.loads(x)))

                page.on("websocket", watch)
                page.goto(f"http://127.0.0.1:{port}/?transient")
                page.locator("#status:not(.off)").wait_for()
                assert page.is_checked("#auto")
                page.uncheck("#auto")
                output = []
                for entry in sequence:
                    if isinstance(entry, int):
                        previous = page.locator(".notice").count()
                        page.fill("#days", str(entry))
                        page.locator("#advance button").click()
                        page.locator(".notice").nth(previous).wait_for()
                        continue
                    test = isinstance(entry, tuple)
                    message = entry[0] if test else entry
                    count = page.locator("article.user").count()
                    before = len(frames)
                    page.fill("#text", message)
                    page.press("#text", "Enter")
                    page.locator("article.user").nth(count).wait_for(timeout=18000)
                    sample = next(x for x in frames[before:] if x["type"] == "step")
                    lines = page.locator("article.reply")
                    display = lines.last.locator("p").inner_text() if sample["text"] else ""
                    assert display == sample["text"] and page.is_visible("#disposition")
                    state = page.inner_text("#disposition")
                    row = dict(
                        message=message,
                        reply=display,
                        mood=sample["mood"],
                        state=state,
                        sources=sample["sources"],
                    )
                    if test:
                        _, pattern, source = entry
                        passed = bool(re.search(pattern, display))
                        if source is not None:
                            passed = passed and row["sources"] == ([source] if source else [])
                            if passed and source:
                                link = lines.last.locator(".ref").first
                                link.click()
                                assert page.locator("#u" + str(source)).evaluate(
                                    "row=>row.classList.contains('flash')"
                                )
                        if name == "withdraw" and count == 1:
                            passed = passed and sample["mood"] == "neutral"
                        row["passed"] = passed
                        report["questions"] += 1
                        report["ok"] += int(passed)
                    output.append(row)
                    assert not page.inner_text("#alert")
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.close()
                report["groups"][name] = output
                print(name, [r for r in output if not r.get("passed", True)], flush=True)
        finally:
            browser.close()
    path = ROOT / "results" / ("impressions_" + tag + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["ok"], report["questions"], report["errors"])
    if report["errors"] or report["ok"] != report["questions"]:
        raise SystemExit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tag", required=True)
    run(**vars(ap.parse_args()))
