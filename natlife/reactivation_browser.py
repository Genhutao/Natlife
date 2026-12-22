"""Exercise real foreground, silent, volunteered and interrupted recall without a profile."""

import argparse
import json
import time

from playwright.sync_api import sync_playwright

from .concept_train import ROOT


class Session:
    def __init__(self, browser, port, auto, mode, width):
        p = self.page = browser.new_page(viewport={"width": width, "height": 850})
        self.events = []
        self.errors = []
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.on(
            "websocket",
            lambda ws: ws.on("framereceived", lambda raw: self.events.append(json.loads(raw))),
        )
        p.goto(f"http://127.0.0.1:{port}/?transient")
        p.locator("#status:not(.off)").wait_for()
        assert not p.is_checked("#journal") and not p.is_checked("#keepProfile")
        if not auto:
            p.uncheck("#auto")
            self.wait(lambda e: e["type"] == "auto" and not e["auto"])
        if mode != "deep":
            p.select_option("#intensity", mode)
            self.wait(lambda e: e["type"] == "attention" and e["attention"] == mode)

    def wait(self, match, start=0, timeout=19):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            for e in self.events[start:]:
                if e["type"] == "error":
                    raise AssertionError(e)
                if match(e):
                    return e
            self.page.wait_for_timeout(50)
        raise AssertionError([(e["type"], e.get("summary"), e.get("text")) for e in self.events[-9:]])

    def say(self, text):
        p = self.page
        n = len(self.events)
        p.fill("#text", text)
        p.press("#text", "Enter")
        e = self.wait(lambda e: e["type"] == "step" and e["input"] == text, n)
        print(text, e["text"], e["sources"], e.get("focus", {}).get("evidence"), flush=True)
        return e

    def seed(self, days):
        self.say("手环在纸盒里。")
        self.say("纸盒在客厅。")
        self.page.fill("#days", str(days))
        self.page.click("#advance button")
        self.wait(lambda e: e["type"] == "day")
        msg = self.say("手环在哪儿？")
        assert msg["focus"]["evidence"] in ("unknown", "partial") and "客厅" not in msg["text"]
        self.initial = msg["growth"]

    def read(self, step):
        e = self.wait(
            lambda e: (
                e["type"] == "awareness" and e["kind"] == "recollect" and e["details"]["step"] == step
            )
        )
        print(step, e["summary"], e["sources"], flush=True)
        assert e["turn"] == 3 and not e["join"]
        return e

    def close(self):
        assert not self.errors and not self.page.text_content("#alert")
        assert not self.page.evaluate("document.documentElement.scrollWidth>innerWidth")
        self.page.close()


def run(port, tag):
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            s = Session(b, port, True, "deep", 1250)
            s.seed(7)
            p = s.page
            draft = "还没说完的话，保留在这里"
            p.fill("#text", draft)
            done = s.read(4)
            assert done["details"]["confirmed"] and set(done["sources"]) == {1, 2, 3}
            e = s.wait(lambda e: e["type"] == "step" and e.get("tick") and e["text"])
            print("volunteered", e["text"], e["sources"], e["deliberation"]["summary"], flush=True)
            assert e["growth"] == s.initial and e["background"] and "客厅" in e["text"]
            assert set(e["sources"]) == {1, 2, 3} and e["focus"]["evidence"] == "recalled"
            assert p.input_value("#text") == draft and p.evaluate("document.activeElement.id==='text'")
            assert p.locator("article.extra").count() == 1
            p.click("#mindHistory>summary")
            p.screenshot(path=str(ROOT / "adapters" / (tag + "_desktop.png")))
            p.click("#mindHistory>summary")
            r = s.say("你怎么知道的？")
            assert "纸盒" in r["text"] and "客厅" in r["text"] and {1, 2}.issubset(r["sources"])
            s.close()

            s = Session(b, port, False, "deep", 408)
            s.seed(7)
            assert s.read(4)["details"]["confirmed"]
            s.page.wait_for_timeout(380)
            assert not any(e.get("tick") for e in s.events)
            assert s.page.locator("article.extra").count() == 0
            s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_mobile.png")))
            r = s.say("手环现在在哪？")
            assert (
                "客厅" in r["text"] and r["focus"]["evidence"] == "recalled" and r["growth"] == s.initial
            )
            s.close()

            s = Session(b, port, False, "off", 1170)
            s.seed(7)
            s.page.wait_for_timeout(5800)
            r = s.say("手环现在在哪？")
            assert "客厅" not in r["text"] and not any(e["type"] == "awareness" for e in s.events)
            s.close()

            s = Session(b, port, True, "deep", 1130)
            s.seed(7)
            s.read(2)
            offset = len(s.events)
            s.say("现在手环移到了阳台。")
            r = s.say("手环在哪儿？")
            assert "阳台" in r["text"] and 4 in r["sources"]
            s.page.wait_for_timeout(4800)
            assert not any(
                (e.get("turn") == 3 and (e["type"] == "awareness" or e.get("tick")))
                or (e.get("tick") and "客厅" in e["text"])
                for e in s.events[offset:]
            )
            s.close()

            s = Session(b, port, True, "deep", 1220)
            s.seed(24)
            assert not s.read(4)["details"]["confirmed"]
            s.page.wait_for_timeout(3500)
            assert not any(e.get("tick") and e.get("text") for e in s.events)
            s.close()
            print("five isolated browser scenarios passed", flush=True)
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", default="recall")
    a = p.parse_args()
    if not a.tag.replace("_", "").isalnum():
        p.error("invalid name")
    run(a.port, a.tag)
