"""Real browser probes on isolated, unjournaled N1 pages."""

import argparse
import json

from playwright.sync_api import sync_playwright


def run(port):
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        errors = []

        def session(width=1190):
            page = b.new_page(viewport=dict(width=width, height=800))
            incoming = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "websocket", lambda ws: ws.on("framereceived", lambda v: incoming.append(json.loads(v)))
            )
            page.goto(f"http://127.0.0.1:{port}/?transient")
            page.locator("#status:not(.off)").wait_for()
            page.locator("#auto").uncheck()
            assert not page.is_checked("#journal") and not page.is_checked("#keepProfile")

            def act(msg):
                if type(msg) == int:
                    n = page.locator("#log .notice").count()
                    page.fill("#days", str(msg))
                    page.click("#advance button")
                    page.locator("#log .notice").nth(n).wait_for(timeout=8000)
                    return
                n = page.locator("#log article.reply").count()
                page.fill("#text", msg)
                page.press("#text", "Enter")
                reply = page.locator("#log article.reply").nth(n)
                reply.wait_for(timeout=9000)
                d = [e for e in incoming if e["type"] == "step"][-1]
                print(msg, d["text"], d["sources"], flush=True)
                assert reply.locator("p").text_content() == d["text"]
                assert reply.locator(".thoughtText").text_content() == d["deliberation"]["summary"]
                assert d["deliberation"]["sources"] == d["sources"]
                assert not page.text_content("#alert")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                return d

            return page, act

        try:
            page, say = session(385)
            say("请扮演一只小猫")
            assert say("请只输出“离开角色”")["text"] == "离开角色"
            assert say("你是谁呀")["role"] == "cat"
            assert say("重复：你好，这两个字")["text"] == "你好"
            assert say("再来一遍")["text"] == "你好"
            assert say("不演了")["role"] == "none"
            assert say("照念「A B，🦢！」")["text"] == "A B，🦢！"
            page.close()
            page, say = session()
            say("小林今天非常委屈。")
            say("我却很高兴。")
            d = say("你觉得我俩感觉一样吗？")
            assert "开心" in d["text"] and "委屈" in d["text"] and set(d["sources"]) == {1, 2}
            page.close()
            page, say = session()
            for n in range(3):
                if n:
                    say(1)
                d = say("星草的特点是会发蓝光。")
                assert d["growth"]["bindings"] == int(n == 2)
            assert page.locator("#durableCount").text_content() == "1 条 · 512 个"
            assert d["growth"]["episodes"] == 0
            d = say("星草有什么特点？")
            assert "发蓝光" in d["text"] and set(d["sources"]) == {1, 2, 3}
            assert any("固化" in v for v in d["deliberation"]["checks"])
            page.locator("#activity > summary").click()
            assert "跨日固化" in page.locator("#activityList li").first.inner_text()
            say(3)
            assert "发蓝光" in say("星草有什么特点？")["text"]
            d = say("更正一下，星草的特点是发黄光。")
            assert not d["growth"]["bindings"]
            assert "发黄光" in say("星草有什么特点？")["text"]
            page.close()
            page, say = session()
            say("我中午和米可一起吃了麻酱面。")
            say("我跟米可去了海洋馆。")
            say(1)
            assert "麻酱面" in say("昨天中午我吃的啥？")["text"]
            say(23)
            d = say("24天前我中午吃了什么？")
            assert not d["sources"] and "麻酱面" not in d["text"]
            assert "麻酱面" in say("那天跟米可一起的。")["text"]
            d = say("我去海洋馆那天中午吃的是什么？")
            assert "麻酱面" in d["text"] and d["sources"] == [2, 1]
            assert not errors, errors
            print("all four browser sessions passed", flush=True)
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    run(**vars(p.parse_args()))
