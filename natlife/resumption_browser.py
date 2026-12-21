"""Inspect actual, isolated chat pages with and without queued utterances.

Launch against an already running local server with --turn-taking and --proactive.
The checks compare each rendered turn with the last socket event, including quiet turns.
"""

import argparse
import json
from time import monotonic

from playwright.sync_api import sync_playwright

from .resumption_audit import KNOWN, LIVE


def run(port):
    errors = []
    traces = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for label, turns in {**LIVE, **{"known" + str(i): v for i, v in enumerate(KNOWN)}}.items():
                page = browser.new_page(
                    viewport=dict(width=395 if len(traces) % 2 else 1090, height=860)
                )
                events = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.on(
                    "websocket",
                    lambda ws: ws.on("framereceived", lambda raw: events.append(json.loads(raw))),
                )
                page.goto(f"http://127.0.0.1:{port}/?transient")
                page.locator("#status:not(.off)").wait_for(timeout=16000)
                page.locator("#auto").uncheck()
                assert not page.is_checked("#journal") and not page.is_checked("#keepProfile")
                rows = []
                for text in turns:
                    prior = len(events)
                    replies = page.locator("#log article.reply")
                    count = replies.count()
                    page.fill("#text", text)
                    page.press("#text", "Enter")
                    deadline = monotonic() + 12
                    while not (step := [e for e in events[prior:] if e["type"] == "step"]):
                        if monotonic() > deadline:
                            raise AssertionError((label, text, page.text_content("#alert")))
                        page.wait_for_timeout(30)
                    assert len(step) == 1
                    result = step[0]
                    reply = result["text"]
                    if reply:
                        rendered = replies.nth(count)
                        rendered.wait_for(timeout=7500)
                        assert rendered.locator("p").text_content() == reply
                        assert (
                            rendered.locator(".thoughtText").text_content()
                            == result["deliberation"]["summary"]
                        )
                    assert replies.count() == count + int(bool(reply))
                    assert not page.text_content("#alert")
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    rows.append(
                        (text, reply, result.get("floor"), result.get("resumed"), result.get("sources"))
                    )
                print(label, rows, flush=True)
                traces[label] = rows
                page.close()
            assert not errors, errors
        finally:
            browser.close()
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    run(**vars(parser.parse_args()))
