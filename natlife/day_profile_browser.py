"""Headless smoke test against an N1 server started with a disposable --profile-folder.

Use a fresh port without --journal. Both browsers start in empty contexts.
This deliberately retains the two synthetic profiles in that test folder.
"""

import argparse

from .concept_train import ROOT
from .reactivation_browser import Session, sync_playwright


def reconnect(s):
    n = len(s.events)
    s.page.goto(s.page.url.split("?", 1)[0])
    e = s.wait(lambda x: x["type"] == "profile", n, 45)
    print("profile", e["profile"]["enabled"], e["day_memory"], e.get("day"), flush=True)
    assert e["profile"]["enabled"] and not e["profile"].get("failed")
    assert not s.page.is_checked("#journal")
    if s.page.is_checked("#auto"):
        s.page.uncheck("#auto")
    return e["day_memory"]


def advance(s, n=1):
    i = len(s.events)
    s.page.fill("#days", str(n))
    s.page.click("#advance button")
    return s.wait(lambda e: e["type"] == "day", i)


def test_sessions(b, port):
    s = Session(b, port, False, "deep", 1150)
    u = Session(b, port, False, "deep", 398)
    try:
        a = reconnect(s)
        assert a["blocks"] == 0
        a = s.say("我今天在书柜找到了相机。")
        assert a["day_memory"]["blocks"] == 1
        advance(s)
        a = s.say("我又在书柜找到了相机。")
        assert a["day_memory"]["supported"] == 1
        c = reconnect(u)
        assert c["blocks"] == 0
        a = u.say("我通常在哪里找到相机？")
        assert "书柜" not in a["text"]
        a = reconnect(s)
        assert a["supported"] == 1
        a = s.say("我通常在哪里找到相机？")
        assert a["sources"] == [1, 2] and "书柜" in a["text"]
        s.page.screenshot(path=str(ROOT / "adapters" / f"day_profile_{port}.png"))
        advance(s, 180)
        assert not reconnect(s)["blocks"]
        assert "书柜" not in s.say("我通常在哪里找到相机？")["text"]
        print("profile round trip and decay ok", flush=True)
    finally:
        s.close()
        u.close()


def main(port):
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            test_sessions(b, port)
        finally:
            b.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    main(parser.parse_args().port)
