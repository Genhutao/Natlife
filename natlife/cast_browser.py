"""Exercise real deliveries in isolated tabs, with user interruptions and no injected ticks."""

import argparse
import json
import time

from playwright.sync_api import sync_playwright

from .concept_train import ROOT


def run(port, tag):
    url = f"http://127.0.0.1:{port}/?transient"
    errors = []
    records = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def open_chat(mobile=False):
            p = browser.new_page(viewport={"width": 390 if mobile else 1280, "height": 844})
            p.on("pageerror", lambda exc: errors.append(str(exc)))
            p.goto(url)
            p.locator("#status:not(.off)").wait_for()
            assert p.is_checked("#auto")
            return p

        def send(p, text, wait=True):
            n = p.locator("article.reply").count()
            p.fill("#text", text)
            p.press("#text", "Enter")
            if wait:
                p.locator("article.reply").nth(n).wait_for(timeout=12000)

        def review(p, label):
            assert not p.text_content("#alert")
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
            result = dict(
                log=[
                    dict(
                        kind=line.get_attribute("class"),
                        text=line.locator("p").inner_text(),
                        meta=line.locator("small").all_text_contents(),
                    )
                    for line in p.locator("article").all()
                ],
                extra=p.locator("article.extra p").all_text_contents(),
                refs=p.locator("article.extra small").all_text_contents(),
                answers=p.locator("article.reply p").all_text_contents(),
            )
            print(label, result["answers"], result["extra"], result["refs"], flush=True)
            records[label] = result
            return result

        try:
            gift, road, ring, stop, interrupt = [open_chat(i % 2) for i in range(5)]
            for p in (gift, road, ring, stop, interrupt):
                send(p, "你来扮演骑士" if p in (road, ring, interrupt) else "你扮演猫咪")
                if p == gift:
                    send(p, "我送你一条黄丝巾")
                if p == road:
                    send(p, "我们去月光湖吧")
                    send(p, "起雾了，我们迷路了怎么办")
                if p == ring:
                    send(p, "替我保管一下绿玉环")
                if p == stop:
                    send(p, "我送你一条蓝围巾")
                    send(p, "先别打扰我", False)
                if p == interrupt:
                    send(p, "替我保管一下油纸伞")
                    send(p, "我今天很伤心")
            started = time.monotonic()
            for p in (gift, ring, road):
                p.locator("article.extra").first.wait_for(timeout=26000)
            gift.wait_for_timeout(max(0, int((14 - (time.monotonic() - started)) * 1000)))
            for p, case, word in (
                (gift, "cat", "黄丝巾"),
                (road, "weather", "月光湖"),
                (ring, "guard", "绿玉环"),
            ):
                check = review(p, case)
                assert (
                    len(check["extra"]) == 1 and word in check["extra"][0] and "#2" in check["refs"][0]
                )
            assert any(
                x in records["weather"]["extra"][0]
                for x in ("雾", "方向", "路标", "来路", "位置", "哪儿", "地方")
            )
            assert not review(stop, "silence")["extra"]
            assert not any("油纸伞" in x for x in review(interrupt, "topic_change")["extra"])
            send(gift, "我送给你的是什么")
            send(ring, "我叫南歌")
            send(ring, "以后你叫枫舟")
            send(ring, "你叫什么")
            send(ring, "我叫什么")
            send(ring, "我让你保管什么")
            before = review(ring, "dual_identity")
            assert all(
                x in s for x, s in zip(("枫舟", "南歌", "绿玉环"), before["answers"][-3:], strict=True)
            )
            send(ring, "不演了")
            send(ring, "你叫什么")
            send(ring, "我叫什么")
            after = review(ring, "exit")
            assert "枫舟" not in after["answers"][-2] and "南歌" in after["answers"][-1]
            gift.wait_for_timeout(7500)
            queried = review(gift, "recall")
            assert len(queried["extra"]) == 1 and "黄丝巾" in queried["answers"][-1]
            assert not errors, errors
        finally:
            browser.close()
    (ROOT / "results" / f"browser_{tag}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument(
        "--tag",
        choices=(
            "n1_viewpoint",
            "n1_nuance",
            "n1_discourse",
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
    run(**vars(p.parse_args()))
