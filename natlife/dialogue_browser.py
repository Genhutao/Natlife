"""Interact with fresh local browser sessions and verify the generated replies and provenance."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def run(port=18087, links=False):
    url = f"http://127.0.0.1:{port}/"
    rows = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def tab(width=1280):
            page = browser.new_page(viewport={"width": width, "height": 840})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.locator("#status:not(.off)").wait_for(timeout=20000)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            return page

        def say(page, question):
            n = page.locator("article.reply").count()
            page.fill("#text", question)
            page.press("#text", "Enter")
            item = page.locator("article.reply").nth(n)
            item.wait_for(timeout=25000)
            reply = item.locator("p").inner_text()
            row = dict(
                input=question,
                reply=reply,
                source=item.locator("small").inner_text(),
                emotion=page.inner_text("#feeling"),
                role=page.inner_text("#role"),
            )
            print(row, flush=True)
            rows.append(row)
            return reply

        first = tab()
        first.screenshot(path=str(ROOT / "adapters" / "n1_entry.png"))
        say(first, "今天中午我和阿秋一起吃了香菇面。")
        other = tab(390)
        other.locator("#auto").uncheck()
        say(other, "你可以当我的情感伙伴吗")
        say(other, "你能理解我说的话吗")
        assert say(other, "你只要回答能或者不能") == "能"
        say(other, "可以扮演咏汐嘛")
        assert "咏汐" in say(other, "你叫什么")
        say(other, "没让你回来呀")
        assert "咏汐" in say(other, "你是谁")
        other.screenshot(path=str(ROOT / "adapters" / "n1_mobile.png"))
        assert "香菇面" not in other.inner_text("#log")
        assert other.evaluate("document.documentElement.scrollWidth<=innerWidth")
        first.wait_for_selector("article.idle", timeout=32000)
        spontaneous = first.inner_text("article.idle")
        rows.append({"spontaneous": spontaneous})
        print(spontaneous, flush=True)
        assert "香菇面" in spontaneous and "来源 #1" in spontaneous
        first.locator("article.idle .ref").click()
        assert first.is_visible("#u1.flash")
        first.locator("#advance button").click()
        first.wait_for_selector(".notice")
        assert "香菇面" in say(first, "昨天中午我吃了啥？")
        first.fill("#days", "23")
        first.locator("#advance button").click()
        first.locator(".notice").nth(1).wait_for()
        assert "香菇面" not in say(first, "24天前中午吃了什么？")
        assert "香菇面" in say(first, "24天前中午我和阿秋一起吃了什么？")
        assert "香菇面" not in say(first, "24天前中午我和阿冬一起吃了什么？")
        first.screenshot(path=str(ROOT / "adapters" / "n1_calendar_chat.png"))
        third = tab()
        say(third, "我有点失落")
        third.click("#tick")
        third.wait_for_selector("article.idle")
        say(third, "我现在只想让你听我说")
        say(third, "先别打扰我")
        third.click("#tick")
        third.get_by_text("空闲 · 等待下一条消息").wait_for()
        assert third.locator("article.idle").count() == 1
        third.on("dialog", lambda d: d.accept())
        third.click("#reset")
        third.locator("#welcome").wait_for()
        assert third.locator("article").count() == 0 and third.inner_text("#source") == "—"
        third.locator("#auto").uncheck()
        before = say(third, "你好呀")
        third.select_option("#intent", "sad")
        third.click("#correct")
        third.wait_for_selector("#undo:enabled")
        changed = third.inner_text("article.reply p")
        assert changed != before and "难过" in third.inner_text("#feeling")
        assert "298" in third.inner_text("#parameters")
        third.screenshot(path=str(ROOT / "adapters" / "n1_feedback.png"))
        third.click("#undo")
        third.wait_for_selector("#correct:enabled")
        assert third.inner_text("article.reply p") == before and third.inner_text(
            "#parameters"
        ).endswith(" 0")
        third.select_option("#intent", "listen")
        third.click("#correct")
        third.wait_for_selector("#undo:enabled")
        corrected = third.inner_text("article.reply p")
        after = say(third, "你好呀")
        assert third.is_disabled("#undo") and "倾听" in third.inner_text("#guess")
        log = dict(before=before, correction=changed, alternative=corrected, repeated=after)
        print(log, flush=True)
        rows.append(log)
        third.click("#reset")
        third.locator("#welcome").wait_for()
        assert say(third, "你好呀") == before
        assert other.inner_text("#parameters").endswith(" 0")
        pages = [first, other, third]
        if links:
            fourth = tab(390)
            pages.append(fourth)
            fourth.locator("#auto").uncheck()
            say(fourth, "今天我跟程雨一起去了海洋馆。")
            say(fourth, "今天中午我和程雨一起吃了冰粉。")
            fourth.fill("#days", "24")
            fourth.locator("#advance button").click()
            fourth.wait_for_selector(".notice")
            assert "冰粉" in say(fourth, "我去海洋馆那天中午吃了什么？")
            assert fourth.inner_text("#source") == "#1 → #2"
            refs = fourth.locator("article.reply").last.locator(".ref")
            assert refs.count() == 2
            for i in range(2):
                refs.nth(i).click()
                assert fourth.is_visible(f"#u{i + 1}.flash")
            fourth.screenshot(path=str(ROOT / "adapters" / "n1_link_chat.png"))
            assert "冰粉" not in say(fourth, "24天前中午我吃的是什么？")
            assert "冰粉" in say(fourth, "那天我跟程雨一起的。")
            assert "冰粉" not in say(fourth, "我跟程语去海洋馆的那一天，中午吃的什么？")
            say(fourth, "我有点失落")
            assert "难过" in fourth.inner_text("#feeling")
            fourth.fill("#days", "1")
            fourth.locator("#advance button").click()
            fourth.locator(".notice").nth(1).wait_for()
            assert "失落" in say(fourth, "昨天我感到怎么样？")
            assert "小樱" in say(fourth, "我可以叫你小樱吗")
            assert "小樱" in say(fourth, "你是谁呀")
            assert fourth.evaluate("document.documentElement.scrollWidth<=innerWidth")
        for p in pages:
            assert not p.text_content("#alert")
            p.close()
        browser.close()
    assert not errors, errors
    (ROOT / "adapters" / f"dialogue_web_{port}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18087)
    p.add_argument("--links", action="store_true")
    run(**vars(p.parse_args()))
