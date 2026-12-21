"""Real wall-clock waits test that stopped continuations do not leak between conversations."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def run(port):
    root = f"http://127.0.0.1:{port}/"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:

            def tab(w):
                p = browser.new_page(viewport={"width": w, "height": 850})
                p.on("pageerror", lambda x: errors.append(str(x)))
                p.goto(root)
                p.wait_for_selector("#status:not(.off)")
                return p

            def say(p, text):
                n = p.locator("#log .user").count()
                p.fill("#text", text)
                p.press("#text", "Enter")
                p.locator("#log .user").nth(n).wait_for()

            a = tab(1200)
            b = tab(385)
            c = tab(1200)
            say(a, "给我讲个小故事")
            a.locator(".reply").wait_for()
            say(a, "先别接着讲了，不用回复")
            say(b, "先听我把话讲完")
            say(b, "我有点紧张")
            say(c, "我今天有点难过")
            say(c, "你可以先听我说吗？")
            c.locator(".reply").nth(1).wait_for()
            a.wait_for_timeout(6600)
            assert a.locator(".reply").count() == 1 and a.locator(".extra").count() == 0
            assert b.locator(".reply,.extra").count() == 0
            assert c.locator(".extra").count() == 0
            received = c.locator(".reply p").last.inner_text()
            print("listening", received, flush=True)
            assert received == "你慢慢讲，我先不插话。", received
            say(a, "接着讲吧")
            say(b, "好啦，咱们可以聊聊了")
            a.locator(".reply").nth(1).wait_for()
            b.locator(".reply").wait_for()
            assert "信纸" in a.locator(".reply p").last.inner_text()
            assert "紧张" in b.locator(".reply p").last.inner_text()
            assert "来源 #2" in b.locator(".reply small").last.inner_text()
            a.locator(".extra").first.wait_for(timeout=28000)
            final = a.locator(".extra p").last.inner_text()
            assert "星" in final
            result = []
            for page in (a, b, c):
                assert not page.inner_text("#alert")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                result.append(
                    dict(
                        headline=page.inner_text("#headline"),
                        text=page.locator("#log article p").all_text_contents(),
                    )
                )
            print(result, flush=True)
            assert not errors, errors
            (Path(__file__).parent / "adapters" / f"turns_{port}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8"
            )
        finally:
            browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18104)
    run(**vars(parser.parse_args()))
