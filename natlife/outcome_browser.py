"""Browser repro on a fresh context. No journal. Erase only the new synthetic profile."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .reactivation_browser import Session


class Visit(Session):
    def __init__(self, browser, port):
        self.events = []
        self.errors = []
        p = self.page = browser.new_page(viewport={"width": 1250, "height": 940})
        p.add_init_script("localStorage.setItem('galaxy.n1.journal','off')")
        p.on("pageerror", lambda e: self.errors.append(str(e)))
        p.on(
            "websocket",
            lambda ws: ws.on("framereceived", lambda raw: self.events.append(json.loads(raw))),
        )
        p.goto(f"http://127.0.0.1:{port}/")
        profile = self.connected(0)["profile"]
        assert profile["turn"] == 0 and profile["revision"] == 0
        self.created = profile["handle"]

    def connected(self, n):
        e = self.wait(lambda row: row["type"] == "profile", n)
        assert e["profile"]["enabled"]
        assert not self.page.is_checked("#journal")
        if self.page.is_checked("#auto"):
            self.page.uncheck("#auto")
            self.wait(lambda row: row["type"] == "auto" and not row["auto"], n)
        return e

    def counts(self, result):
        count = result["outcomes"]["parameters"]
        concepts = result["profile"]["growth"]["parameters"]
        assert self.page.locator("#weightCount").text_content() == f"{count + concepts} 个"
        assert self.page.locator("#conceptCount").text_content() == f"{concepts} 个"

    def reconnect(self):
        n = len(self.events)
        self.page.reload()
        result = self.connected(n)
        assert result["profile"]["handle"] == self.created
        assert not self.page.locator("article.bubble").count()
        self.counts(result)
        return result["outcomes"]

    def remove(self):
        p = self.page
        if p.is_closed():
            return
        if p.evaluate("localStorage.getItem('galaxy.n1.profile')") == self.created:
            n = len(self.events)
            p.once("dialog", lambda dialog: dialog.accept())
            p.click("#eraseProfile", timeout=6000)
            self.wait(lambda e: e.get("erased"), n)
            assert p.evaluate("localStorage.getItem('galaxy.n1.profile')") is None

    def advance(self):
        n = len(self.events)
        self.page.fill("#days", "1")
        self.page.click("#advance button")
        return self.wait(lambda e: e["type"] == "day", n)

    def trial(self, q):
        e = self.say(q)
        assert e.get("style") == "outcome", (q, e["text"], e.get("operation"))
        assert e["profile"]["enabled"] and not (e.get("journal") or {}).get("enabled")
        assert e["outcomes"]["parameters"] > 0
        self.counts(e)
        return e


def run(port, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            s = Visit(browser, port)
            try:
                references = [[], []]
                samples = (
                    "我去图书馆试了骑车，很快。",
                    "我去图书馆试了坐公交，特别慢。",
                    "我去图书馆试了骑车，累得够呛。",
                    "我去图书馆试了坐公交，很省力。",
                )
                ask = "我要去图书馆，赶时间，选坐公交还是骑车？"
                for day in range(3):
                    if day:
                        s.advance()
                    for i, text in enumerate(samples):
                        e = s.trial(text)
                        references[i // 2].append(e["turn"])
                        assert e["operation"]["committed"]
                    if day == 0:
                        repeated = s.trial(samples[0])
                        assert repeated["operation"]["status"] == "duplicate"
                        assert repeated["outcomes"] == e["outcomes"]
                    if day < 2:
                        early = s.trial(ask)
                        assert early["operation"]["status"] == "early"
                        assert early["outcomes"]["days"] == day + 1
                stats = e["outcomes"]
                assert stats["trials"] == 12 and stats["qualified"] == 4
                assert s.reconnect() == stats
                assert "12 次" in s.page.locator("#outcomeCount").text_content()
                quick = s.trial(ask)
                assert "骑车" in quick["text"] and set(quick["sources"]) == set(references[0])

                def actual(x):
                    return x.get("turn") == quick["turn"] and x.get("kind") == "counterfactual"

                review = quick.get("attention_result") or {}
                if not actual(review):
                    review = s.wait(actual)
                assert review["details"]["choice_depends_on_weights"] and review["details"][
                    "control"
                ] == [0.0, 0.0]
                assert set(review["sources"]) == set(references[0])
                s.page.locator("#mindHistory>summary").click()
                s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_weights.png")))
                why = s.trial("为什么推荐这个办法？")
                assert set(why["sources"]) == set(references[0]) and "骑车" in why["text"]
                slow = s.trial("下次去图书馆，我已经很累了，你推荐哪招？")
                assert "坐公交" in slow["text"] and set(slow["sources"]) == set(references[1])
                change = s.trial("刚按你的建议试了，累得够呛。")
                assert change["operation"]["status"] == "conflict"
                assert change["outcomes"]["disputed"] == 1
                assert s.reconnect() == change["outcomes"]
                last = s.trial("我要去图书馆，我已经很累了，选坐公交还是骑车？")
                assert last["operation"]["status"] == "conflict" and not last["operation"]["known"]
                assert set(last["sources"]) == set(references[1] + [slow["turn"], change["turn"]])
                s.page.set_viewport_size({"width": 408, "height": 840})
                assert not s.page.evaluate("document.documentElement.scrollWidth>innerWidth")
                print("verified", stats, review["summary"], last["sources"])
            finally:
                s.remove()
            s.close()
        finally:
            browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", default="outcome")
    run(**vars(p.parse_args()))
