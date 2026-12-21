"""Run against an N1 growth server with real idle periods and isolated, unsaved browser pages."""

import argparse
import json
from math import isclose

from playwright.sync_api import sync_playwright


def run(port):
    url = f"http://127.0.0.1:{port}/?transient"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def tab(width, height):
            mobile = width < 600
            page = browser.new_page(
                viewport=dict(width=width, height=height), is_mobile=mobile, has_touch=mobile
            )
            events = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on(
                "websocket",
                lambda ws: ws.on("framereceived", lambda data: events.append(json.loads(data))),
            )
            page.goto(url)
            page.locator("#status:not(.off)").wait_for()
            assert page.is_checked("#auto")
            assert not page.is_checked("#journal") and not page.is_checked("#keepProfile")
            assert not page.locator("#activity[open]").count()
            assert not page.locator("#activityList li").count()
            return page, events

        def say(page, message):
            n = page.locator("article.user").count()
            page.fill("#text", message)
            page.press("#text", "Enter")
            page.locator("article.user").nth(n).wait_for(timeout=10000)

        def check(page, events):
            assert not page.text_content("#alert")
            assert not page.locator("#pendingThought, article.user .deliberation").count()
            deliveries = [e for e in events if e["type"] == "step" and e["text"]]
            answers = page.locator("#log article:not(.user)").all()
            for article, event in zip(answers, deliveries, strict=True):
                data = event["deliberation"]
                assert data["summary"] and data["elapsed_ms"] >= 0
                assert article.locator("p").text_content() == event["text"]
                assert article.locator("small").count() == 1
                block = article.locator(".deliberation")
                assert block.locator(".thoughtText").text_content() == data["summary"]
                assert block.locator("time").text_content().endswith(
                    " 毫秒" if data["elapsed_ms"] < 1000 else " 秒"
                )
                duration = block.locator("time").get_attribute("datetime")
                assert duration.startswith("PT") and duration.endswith("S")
                assert isclose(float(duration[2:-1]) * 1000, data["elapsed_ms"])
                assert data["model"] in block.locator(".thoughtMeta").text_content()
                assert not block.locator(".thoughtMeta[open]").count()
            assert page.evaluate(
                """() => document.documentElement.scrollWidth <= innerWidth &&
                document.querySelector('#activityList').scrollWidth <=
                document.querySelector('#activityList').clientWidth &&
                document.querySelector('#log').clientHeight > 100 &&
                document.querySelector('#log').scrollWidth <= document.querySelector('#log').clientWidth &&
                document.querySelector('#send').getBoundingClientRect().bottom + scrollY <= innerHeight"""
            )
            rows = page.locator("#activityList li")
            assert str(rows.count()) == page.text_content("#activityCount")
            assert rows.count() == page.locator("#activityList time[datetime]").count()
            print(page.viewport_size, rows.all_text_contents(), flush=True)
            print(page.locator("#log article p").all_text_contents(), flush=True)

        try:
            story, story_events = tab(1260, 830)
            say(story, "给我讲个小故事")
            first = story.locator("article.reply .deliberation")
            if story.locator("#mind").is_visible():
                assert first.get_attribute("open") is None
                first.locator(":scope > summary").click()
            assert first.get_attribute("open") is not None
            first.locator(":scope > summary").click()
            story.fill("#text", "保留这段未发送的草稿")
            mobile, mobile_events = tab(375, 767)
            mobile.locator("#auto").uncheck()
            for message in (
                "石扣放在青盒里。",
                "青盒在阁楼。",
                "石扣由小荷保管。",
                "小荷现在在阁楼。",
                "石扣在哪儿？",
            ):
                say(mobile, message)
            latest = mobile.locator("article.reply").last
            if mobile.locator("#mind").is_visible():
                assert latest.locator(".deliberation:not([open])").count() == 1
                latest.locator(".deliberation > summary").click()
            assert latest.locator(".deliberation[open] + p").count() == 1
            selected = latest.evaluate(
                """row => {
                 const range = document.createRange(), selection = getSelection();
                 range.selectNodeContents(row);
                 selection.removeAllRanges();
                 selection.addRange(range);
                 const visible = selection.toString();
                 selection.removeAllRanges();
                 return visible;
                }"""
            )
            assert latest.locator("p").inner_text() in selected
            assert latest.locator(".thoughtText").inner_text() not in selected
            latest.locator(".thoughtMeta > summary").click()
            assert latest.locator(".thoughtMeta .thoughtRef").count() > 0
            latest.locator(".thoughtMeta > summary").click()
            mobile.locator("#activity > summary").click()
            evidence = mobile.locator("#activityList li:first-child .evidence")
            assert "2 条支持路径" in evidence.locator("summary").inner_text()
            evidence.locator("summary").click()
            assert set(evidence.locator("div").all_text_contents()) == {
                "支持路径#3 → #4",
                "支持路径#1 → #2",
            }
            evidence.locator("button").filter(has_text="#1").click()
            mobile.locator("#u1.flash").wait_for(timeout=1300)
            mobile.locator("#activity > summary").click()
            say(mobile, "小荷现在在展厅。")
            say(mobile, "石扣在哪儿？")
            assert mobile.locator("#activity[open]").count() == 0
            mobile.locator("#activity > summary").click()
            assert "有不同结论" in evidence.locator("summary").inner_text()
            evidence.locator("summary").click()
            assert "其他结论#1 → #2" in evidence.locator("div").all_text_contents()
            assert "支持路径#3 → #6" in evidence.locator("div").all_text_contents()
            assert "展厅" in mobile.locator("article.reply p").last.inner_text()
            assert not any(e.get("background") for e in mobile_events)
            check(mobile, mobile_events)

            interrupted, interrupted_events = tab(320, 568)
            interrupted.locator("#auto").uncheck()
            interrupted.locator("#activity > summary").click()
            for message in ("请你扮演一只小猫。", "送你一只金铃铛。", "我今天快要气疯了。"):
                say(interrupted, message)
            changed = [e for e in interrupted_events if e["type"] == "step"][-1]
            assert changed["plan_cancelled"]
            assert "先前的计划已取消" in interrupted.inner_text("#activityList")
            say(interrupted, "给我讲个小故事")
            say(interrupted, "先不要打扰我")
            final = [e for e in interrupted_events if e["type"] == "step"][-1]
            assert final["preview_discarded"] and not final["plan_cancelled"]
            assert "未采用上次预判" in interrupted.inner_text("#activityList")
            interrupted.click("#tick")
            interrupted.locator("#activityList li").first.filter(has_text="手动推进").wait_for()
            assert not interrupted.locator("article.extra").count()
            check(interrupted, interrupted_events)

            story.locator("article.extra").nth(1).wait_for(timeout=30000)
            assert any(e.get("phase") == "parallel" for e in story_events)
            assert any(e.get("background") and e.get("used_preview") for e in story_events)
            assert first.get_attribute("open") is None
            assert story.input_value("#text") == "保留这段未发送的草稿"
            assert story.evaluate("document.activeElement.id") == "text"
            if story.locator("#mind").is_visible():
                assert story.locator("article.extra .deliberation:not([open])").count() == 2
                for panel in story.locator("article.extra .deliberation > summary").all():
                    panel.click()
            assert story.locator("article.extra .deliberation[open]").count() == 2
            story.locator("#activity > summary").click()
            events = story.inner_text("#activityList")
            assert "自主检查" in events and "采用上一步的预判" in events
            assert "继续考虑，暂不发言" in events and "思考后补发" in events
            if any(e.get("overlap_us", 0) > 0 for e in story_events):
                assert "生成时预判下一步，重叠" in events
            story.locator("#auto").uncheck()
            story.click("#tick")
            story.locator("#activityList li").first.filter(has_text="手动推进").wait_for()
            assert "静置，未发言" in story.inner_text("#activityList")
            assert story.locator("article.extra").count() == 2
            check(story, story_events)

            # Capture the browser's outgoing payload locally, without writing a review to disk.
            saved = []

            def capture(route):
                saved.append(route.request.post_data_json["lines"])
                route.fulfill(json=dict(lines=len(saved[-1]), name="isolated_browser_test"))

            story.route(f"http://127.0.0.1:{port}/review", capture)
            story.click("#saveReview")
            story.locator("#savedReview").filter(has_text="已保存").wait_for()
            assert [line["text"] for line in saved[0]] == story.locator(
                "#log article p"
            ).all_text_contents()
            assert not any(
                text in str(saved[0]) for text in story.locator(".thoughtText").all_text_contents()
            )
            story.on("dialog", lambda d: d.accept())
            story.click("#reset")
            story.locator("#welcome").wait_for()
            assert story.text_content("#activityCount") == "0"
            assert not story.locator(".deliberation, #pendingThought").count()
            assert not story.locator("#activityList li").count()
            assert mobile.locator("#activityList li").count() > 0
            assert not errors, errors
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18146)
    run(p.parse_args().port)
