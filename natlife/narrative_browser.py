"""Live asynchronous message tests. Never call the manual tick endpoint."""

import argparse
import json
import time

from playwright.sync_api import sync_playwright

from .concept_train import ROOT


def run(port, tag):
    url = f"http://127.0.0.1:{port}/?transient"
    errors = []
    results = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def chat(w):
            page = browser.new_page(viewport=dict(width=w, height=840))
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(url)
            page.locator("#status:not(.off)").wait_for()
            assert page.is_checked("#auto")
            return page

        def say(page, text, wait=True):
            n = page.locator(".reply").count()
            page.fill("#text", text)
            page.press("#text", "Enter")
            if wait:
                page.locator(".reply").nth(n).wait_for(timeout=18000)

        def collect(page, label):
            entry = dict(
                user=page.locator("article.user p").all_text_contents(),
                reply=page.locator("article.reply p").all_text_contents(),
                extra=page.locator("article.extra p").all_text_contents(),
                refs=page.locator("article.extra small").all_text_contents(),
            )
            print(label, entry, flush=True)
            results[label] = entry
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not page.text_content("#alert")
            return entry

        try:
            narrative, actor, stop, correction, chatty = (chat(n) for n in (390, 1280, 390, 1300, 390))
            say(stop, "讲个关于纸船的故事")
            say(stop, "现在先别打扰我", False)
            say(correction, "给我讲个关于木偶的故事")
            say(correction, "换个话题吧")
            say(chatty, "我送你一条紫围巾")
            say(narrative, "给我讲个关于白鲸的故事")
            say(actor, "你扮演骑士")
            say(actor, "讲个关于红狐狸的故事")
            start = time.monotonic()
            for p in (narrative, actor):
                try:
                    p.locator("article.extra").nth(1).wait_for(timeout=24000)
                except Exception:
                    collect(p, "incomplete")
                    raise
            stop.wait_for_timeout(max(0, int((19 - (time.monotonic() - start)) * 1000)))
            for p, topic, index in ((narrative, "白鲸", 1), (actor, "红狐狸", 2)):
                sample = collect(p, topic)
                assert len(sample["extra"]) == 2 and all(topic in line for line in sample["extra"])
                assert (
                    topic in sample["reply"][-1]
                    and len(set([sample["reply"][-1], *sample["extra"]])) == 3
                )
                assert all(f"#{index}" in ref for ref in sample["refs"])
                p.locator(".extra .ref").first.click()
                assert p.locator(f"#u{index}").evaluate("r=>r.classList.contains('flash')")
            assert not collect(stop, "quiet")["extra"]
            assert not any("木偶" in line for line in collect(correction, "change")["extra"])
            gift = collect(chatty, "gift")
            assert len(gift["extra"]) == 1 and "紫围巾" in gift["extra"][0]
            assert gift["extra"][0] not in gift["reply"]
            assert not errors, errors
        finally:
            browser.close()
    (ROOT / "results" / f"narrative_{tag}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--tag",
        choices=(
            "n1_shared",
            "n1_aware",
            "n1_tone",
            "n1_associated",
            "n1_revisions",
            "n1_relay",
            "n1_cognate",
            "n1_dialog",
            "n1_scope_v1",
            "n1_everyday",
            "n1_committee",
            "n1_redirect",
            "n1_profile",
            "n1_meaning",
            "n1_clues",
        ),
        required=True,
    )
    run(**vars(parser.parse_args()))
