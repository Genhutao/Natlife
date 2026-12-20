"""Use real idle periods without asking an HTTP endpoint to fabricate turns."""

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent


def run(port=18095):
    url = f"http://127.0.0.1:{port}/"
    recorded = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def tab(mobile=False):
            p = browser.new_page(viewport=dict(width=390 if mobile else 1280, height=840))
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.goto(url)
            p.locator("#status:not(.off)").wait_for()
            p.locator("#world").wait_for()
            assert p.is_checked("#auto") and p.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            )
            return p

        def say(p, text):
            n = p.locator(".reply").count()
            p.fill("#text", text)
            p.press("#text", "Enter")
            p.locator(".reply").nth(n).wait_for()

        def extra(p, n, seconds=29):
            p.locator("article.extra").nth(n - 1).wait_for(timeout=seconds * 1000)

        def inspect(page, label):
            row = dict(
                case=label,
                questions=page.locator("article.user p").all_text_contents(),
                answers=page.locator("article.reply p").all_text_contents(),
                additional=page.locator("article.extra p").all_text_contents(),
                refs=page.locator("article.extra small").all_text_contents(),
                state=page.inner_text("#headline"),
                work=page.inner_text("#worldstate"),
            )
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not page.text_content("#alert")
            print(row, flush=True)
            recorded.append(row)
            return row

        start = tab()
        say(start, "给我讲个小故事")
        since = time.monotonic()
        interrupted = tab(True)
        say(interrupted, "来个小故事")
        say(interrupted, "先别打扰我")
        named = tab(True)
        say(named, "我可以叫你小樱吗")
        free = tab()
        say(free, "不用一直等我，你也可以主动说点什么")
        device = tab()
        device.select_option("#exercise", "hidden_empty")
        device.click("#run")
        device.locator("#stop:enabled").wait_for()
        say(device, "你是谁呀")
        other = tab()
        other.select_option("#exercise", "disputed_actor")
        other.click("#run")
        extra(start, 1)
        start.locator("#headline").filter(has_text="继续想").wait_for(timeout=18000)
        assert start.locator("article.extra").count() == 1
        extra(start, 2)
        story = inspect(start, "automatic_story")
        story["elapsed"] = round(time.monotonic() - since, 1)
        assert (
            len(story["questions"]) == len(story["answers"]) == 1 and len(set(story["additional"])) == 2
        )
        assert all("来源 #1" in s for s in story["refs"])
        assert "信" in story["answers"][0] and any(
            w in story["additional"][0] for w in ("信", "纸", "光")
        )
        assert "灯塔" in story["answers"][0] or "守塔" in story["answers"][0]
        start.screenshot(path=str(ROOT / "adapters" / "initiative_story.png"))
        assert not inspect(interrupted, "interrupted")["additional"]
        extra(named, 1)
        assert "小樱" in inspect(named, "actor")["additional"][0]
        named.screenshot(path=str(ROOT / "adapters" / "initiative_mobile.png"))
        extra(free, 1)
        assert not any("小樱" in s for s in inspect(free, "unsolicited_question")["additional"])
        for p, label in ((device, "self"), (other, "other")):
            p.locator("#worldstate").filter(has_text="已成功").wait_for(timeout=30000)
            p.locator("#stop:disabled").wait_for(timeout=20000)
            result = inspect(p, label)
            assert "收音机" in result["additional"][-1]
            if label == "self":
                assert len(result["questions"]) == 1 and "我" in result["additional"][-1]
            else:
                assert not result["questions"] and any(
                    q in result["additional"][-1] for q in ("他人", "别人", "另一位")
                )
        device.screenshot(path=str(ROOT / "adapters" / "initiative_device.png"))
        start.locator("#auto").uncheck()
        say(start, "讲个短篇故事")
        count = start.locator("article.extra").count()
        start.wait_for_timeout(6400)
        assert start.locator("article.extra").count() == count
        start.click("#tick")
        extra(start, count + 1)
        repeated = inspect(start, "manual")
        assert len(set(repeated["answers"])) == 2
        assert len(set(repeated["additional"])) == 3
        start.on("dialog", lambda d: d.accept())
        start.click("#reset")
        start.locator("#welcome").wait_for()
        assert start.locator("article").count() == 0
        browser.close()
    assert not errors, errors
    (ROOT / "adapters" / f"initiative_browser_{port}.json").write_text(
        json.dumps(recorded, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18095)
    run(**vars(p.parse_args()))
