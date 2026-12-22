"""Isolated end-to-end tests of demand-sensitive attention and speech."""

import argparse
import time

from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .reactivation_browser import Session


def is_idea(e):
    return e["type"] == "awareness" and e["kind"] == "wander"


def run(port, tag):
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            # Session's default branch leaves the service's initial selection intact.
            s = Session(browser, port, False, "deep", 1230)
            page = s.page
            assert page.input_value("#intensity") == "auto"
            start = time.monotonic()
            draft = "这段还在编辑"
            page.fill("#text", draft)
            e = s.wait(lambda e: e["type"] == "awareness" and e.get("effective") == "rest")
            assert e["kind"] == "quiet" and e["number"] == 0
            free = s.wait(is_idea, timeout=30)
            print("initial delay", round(time.monotonic() - start, 2), free["summary"], flush=True)
            assert not free["sources"] and free["details"]["fiction"] and free["turn"] == 0
            assert page.inner_text("#mindLine") == free["summary"] and "想象" in page.inner_text(
                "#mindMeta"
            )
            assert (
                not page.locator("#mindRefs button").count() and not page.locator("#log article").count()
            )
            assert page.input_value("#text") == draft and page.evaluate(
                "document.activeElement.id==='text'"
            )
            assert not any(e.get("tick") for e in s.events)
            page.screenshot(path=str(ROOT / "adapters" / (tag + "_free.png")))
            answer = s.say("刚才你在想什么呀？")
            assert answer["style"] == "reverie" and free["summary"] in answer["text"]
            assert not answer["sources"] and not answer["recorded"]
            assert "想象" in answer["deliberation"]["summary"] and answer["operation"]["available"]
            s.say("蓝卡收在小盒里。")
            s.say("小盒在书房。")
            r = s.say("蓝卡在哪里？")
            assert "书房" in r["text"] and set(r["sources"]) == {2, 3}
            s.wait(lambda e: e["type"] == "awareness" and e["turn"] == 4 and e["kind"] != "quiet")
            assert not any(is_idea(e) and e["turn"] >= 1 for e in s.events)
            assert all(
                free["summary"] not in e.get("text", "") for e in s.events if e.get("turn", 0) > 1
            )
            evidence = s.say("你刚才在想什么？")
            assert evidence["style"] == "reverie" and evidence["operation"]["available"]
            assert not evidence["operation"]["fiction"] and {2, 3}.issubset(evidence["sources"])
            assert "书房" in evidence["text"]
            assert not s.say("说说你刚才的联想")["operation"]["available"]
            page.on("dialog", lambda d: d.accept())
            page.click("#reset")
            s.wait(lambda e: e["type"] == "reset")
            assert page.inner_text("#mindTotal") == "0" and not page.locator("#mindLog li").count()
            r = s.say("你刚才在想什么？")
            assert not r["operation"]["available"] and not r["sources"]
            s.close()

            # Independent mobile page, interrupted before any proposed speech.
            s = Session(browser, port, False, "deep", 375)
            page = s.page
            s.seed(7)
            event = s.read(4)
            assert event["effective"] == "deep" and event["details"]["confirmed"]
            assert not any(is_idea(e) or e.get("tick") for e in s.events)
            assert set(event["sources"]) == {1, 2, 3}
            page.click("#mindHistory>summary")
            page.screenshot(path=str(ROOT / "adapters" / (tag + "_recall.png")))
            page.click("#mindHistory>summary")
            index = len(s.events)
            page.select_option("#intensity", "off")
            s.wait(lambda e: e["type"] == "attention" and e["attention"] == "off", index)
            index = len(s.events)
            page.wait_for_timeout(1900)
            assert not any(e["type"] == "awareness" for e in s.events[index:])
            for mode in ("low", "normal", "deep", "auto"):
                i = len(s.events)
                page.select_option("#intensity", mode)
                s.wait(lambda e: e["type"] == "attention" and e["attention"] == mode, i)
            s.close()

            # A paused tab cannot generate, and its first displayed idea cannot
            # cross a date change. Do not generate any input to solicit an idea.
            s = Session(browser, port, True, "off", 360)
            page = s.page
            page.wait_for_timeout(9200)
            assert not any(e["type"] == "awareness" for e in s.events)
            start = len(s.events)
            page.select_option("#intensity", "auto")
            s.wait(lambda e: e["type"] == "attention" and e["attention"] == "auto", start)
            note = s.wait(is_idea, start, timeout=30)
            assert "想象" in page.inner_text("#mindMeta")
            assert not page.locator("#log article").count()
            page.screenshot(path=str(ROOT / "adapters" / (tag + "_mobile.png")))
            page.fill("#days", "1")
            page.click("#advance button")
            s.wait(lambda e: e["type"] == "day")
            r = s.say("你刚刚在想啥")
            assert not r["operation"]["available"] and note["summary"] not in r["text"]
            s.close()
            print(
                "Autonomous attention, fresh inputs, short recall, expiry, effort, pause and isolation passed",
                flush=True,
            )
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", default="autonomy")
    run(**vars(parser.parse_args()))
