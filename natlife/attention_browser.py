"""Exercise the always-on panel and the two independent user controls in Chromium."""

import argparse
import json
from time import monotonic

from playwright.sync_api import sync_playwright

from .concept_train import ROOT


def run(port, tag="attention"):
    observations = []
    errors = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:

            def tab(width, height):
                p = b.new_page(viewport={"width": width, "height": height})
                events = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.on(
                    "websocket",
                    lambda ws: ws.on("framereceived", lambda raw: events.append(json.loads(raw))),
                )
                p.goto(f"http://127.0.0.1:{port}/?transient")
                p.wait_for_selector("#status:not(.off)")
                ready = next(e for e in events if e["type"] == "ready")
                assert p.is_visible("#mind") and p.input_value("#intensity") == (
                    "auto" if ready.get("autonomy") else "deep"
                )
                assert not p.is_checked("#journal") and not p.is_checked("#keepProfile")

                def wait_for(predicate, timeout=15):
                    until = monotonic() + timeout
                    while monotonic() < until:
                        if result := predicate():
                            return result
                        p.wait_for_timeout(60)
                    raise AssertionError(
                        (
                            p.inner_text("#live"),
                            errors,
                            [(e["type"], e.get("kind")) for e in events[-6:]],
                        )
                    )

                def say(text):
                    i = len(events)
                    p.fill("#text", text)
                    p.press("#text", "Enter")
                    r = wait_for(
                        lambda: next(
                            (e for e in events[i:] if e["type"] == "step" and e.get("input") == text),
                            None,
                        )
                    )
                    print(text, r.get("text"), r.get("sources"), r.get("activity"), flush=True)
                    return r

                return p, events, wait_for, say

            p, events, wait, say = tab(1240, 880)
            p.uncheck("#auto")
            wait(lambda: any(e["type"] == "auto" and not e["auto"] for e in events))
            wait(
                lambda: any(
                    e["type"] == "awareness" and e["kind"] == "quiet" and e["turn"] == 0 for e in events
                )
            )
            assert not p.locator("#log article").count()
            say("手环放在纸盒里。")
            say("纸盒在客厅。")
            final = say("手环在哪儿？")
            assert "客厅" in final["text"] and set(final["sources"]) == {1, 2}
            assert not p.locator(".deliberation[open]").count()
            p.fill("#text", "还没发送的半句话")

            def thoughts(n):
                return [
                    e
                    for e in events
                    if e["type"] == "awareness" and e["turn"] == n and e["kind"] != "quiet"
                ]

            wait(lambda: len(thoughts(3)) >= 2)
            lines = thoughts(3)
            print(
                "without sending", [(e["kind"], e["summary"], e["sources"]) for e in lines], flush=True
            )
            assert any("客厅" in e["summary"] and set(e["sources"]) == {1, 2} for e in lines)
            assert not any(e.get("tick") for e in events)
            assert p.input_value("#text") == "还没发送的半句话"
            assert p.evaluate("document.activeElement.id==='text'")
            assert not p.locator("article.extra").count()
            origin = p.locator("#mind").bounding_box()["y"]
            p.click("#mindHistory>summary")
            assert p.locator("#mindLog li").count() >= 2
            p.screenshot(path=str(ROOT / "adapters" / (tag + "_desktop.png")))
            p.click("#mindHistory>summary")
            p.select_option("#intensity", "off")
            wait(lambda: p.inner_text("#mindStatus") == "已暂停")
            count = len([e for e in events if e["type"] == "awareness"])
            r = say("纸盒现在在门房。")
            assert not r.get("attention_result")
            p.wait_for_timeout(1900)
            assert len([e for e in events if e["type"] == "awareness"]) == count
            assert p.locator("#mind").bounding_box()["y"] == origin
            p.select_option("#intensity", "deep")
            wait(lambda: len(thoughts(4)) >= 1)
            assert not any("客厅" in e["summary"] for e in thoughts(4) if e["kind"] == "association")
            r = say("手环在哪儿？")
            wait(lambda: len(thoughts(5)) >= 1)
            print(
                "after change",
                [(e["kind"], e["summary"]) for e in thoughts(5)],
                r.get("attention_result"),
                flush=True,
            )
            assert "门房" in r["text"]
            p.on("dialog", lambda d: d.accept())
            p.click("#reset")
            wait(lambda: p.inner_text("#mindTotal") == "0" and not p.locator("#log article").count())
            p.wait_for_timeout(1600)
            assert not p.locator("#mindLog li").count()
            observations.append(
                dict(independent=len(lines), focus_preserved=True, paused=True, reset=True)
            )
            p.close()

            p, events, wait, say = tab(375, 767)
            say("给我讲个小故事")
            p.fill("#text", "保留草稿")
            wait(lambda: p.locator("article.extra").count() >= 2, 32)
            assert p.input_value("#text") == "保留草稿"
            assert any(e.get("phase") == "parallel" for e in events)
            assert any(e.get("used_preview") for e in events)
            assert any(e["type"] == "awareness" and e["kind"] != "quiet" for e in events)
            assert not any(e.get("kind") == "error" for e in events)
            durations = [e["overlap_us"] for e in events if e.get("overlap_us", 0) > 0]
            print("story", p.locator("#log article p").all_text_contents(), durations, flush=True)
            assert p.evaluate(
                "document.documentElement.scrollWidth<=innerWidth && document.querySelector('#log').clientHeight>110"
            )
            p.screenshot(path=str(ROOT / "adapters" / (tag + "_mobile.png")))
            observations.append(dict(followups=p.locator("article.extra").count(), overlap_us=durations))
            assert not errors, errors
        finally:
            b.close()
    print(observations, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", default="attention")
    run(**vars(parser.parse_args()))
