"""Actual wall time, Chromium and private test conversations on a running N1 instance."""

import argparse
import json
import time
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright

CASES = (
    ("sad", True, "我今天有点难过。"),
    ("lonely", True, "这几天觉得好孤单。"),
    ("muted", False, "我今天有点难过。"),
    ("happy", True, "我今天很开心。"),
    ("company", True, "可以当我的情感伙伴吗？"),
    ("quiet", True, "让我一个人安静一会儿。"),
    ("event", True, "我下午跟何芳在荷花路吃了炒年糕。"),
    ("link", False, "我下午跟何芳在青山路吃了煎饼。"),
    ("two", True, "我下午跟何芳在青山路吃了煎饼。"),
    ("math", True, "四加八等于多少？"),
)


def ready(s):
    hello = s.wait(lambda r: r["type"] == "ready")
    assert hello["continuous"] and hello["autonomy"]
    assert s.page.locator("#intensity option[value=off]").is_disabled()
    assert s.page.locator("#impulseStrip").is_visible()
    return hello["ambient"]


def run(port, tag):
    path = ROOT / "results" / ("impulse_browser_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        sess = {}
        try:
            # No session or page is open during this interval.
            s = Session(browser, port, True, "auto", 980)
            first = ready(s)
            s.close()
            time.sleep(10)
            for label, active, text in CASES:
                s = Session(browser, port, active, "auto", 404 if label == "muted" else 1170)
                if not sess:
                    second = ready(s)
                    assert second["checks"] > first["checks"] and not second["errors"]
                else:
                    ready(s)
                if label in ("link", "two"):
                    s.say("昨天我跟何芳在文化宫吃了炒面。")
                    s.say("我上午跟李明在新城吃了豆花。")
                out = s.say(text)
                assert out["impulse"]["turn"] == (3 if label in ("link", "two") else 1)
                sess[label] = s
            sess["lonely"].page.fill("#text", "这句话没有发送")
            start = time.monotonic()
            while time.monotonic() - start < 144:
                sess["sad"].page.wait_for_timeout(1200)
            for label in ("muted", "company"):
                sess[label].page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + label + ".png")))
            results = {}
            for label, s in sess.items():
                records = [e for e in s.events if "impulse" in e and e["impulse"]["turn"]]
                history = [e for e in records if e["type"] == "awareness"]
                assert not any(e.get("kind") == "error" or e["type"] == "error" for e in s.events)
                checks = [
                    (e["impulse"]["elapsed"], e["impulse"]["pressure"], e["impulse"]["checks"])
                    for e in history
                ]
                sent = [
                    dict(
                        text=e["text"],
                        style=e["style"],
                        sources=e["sources"],
                        age=(e.get("operation") or {}).get("since_speech"),
                        elapsed=e["impulse"]["elapsed"],
                        pressure_after=e["impulse"]["pressure"],
                    )
                    for e in records
                    if e["type"] == "step" and e.get("tick") and e["text"]
                ]
                print(label, len(history), sent, flush=True)
                results[label] = dict(
                    first=next(
                        e["text"] for e in reversed(records) if e["type"] == "step" and not e["tick"]
                    ),
                    sent=sent,
                    checks=checks,
                    kinds=[e["kind"] for e in history],
                    associations=[
                        dict(summary=e["summary"], sources=e["sources"], action=e["details"]["action"])
                        for e in history
                        if e["kind"] == "resonance"
                    ],
                    strip=s.page.inner_text("#impulseStrip"),
                )
                assert len(history) > 10 and all(x[2] < y[2] for x, y in zip(checks, checks[1:]))
                assert all(row["pressure_after"] < 0.001 for row in sent)
            s = sess["muted"]
            assert max(x[1] for x in results["muted"]["checks"]) > 0.60
            assert sess["lonely"].page.input_value("#text") == "这句话没有发送"
            for key in ("quiet", "math", "muted", "link"):
                assert results[key]["sent"] == []
            n = len(s.events)
            s.page.check("#auto")
            s.wait(lambda e: e["type"] == "auto" and e["auto"], n)
            after = s.wait(lambda e: e["type"] == "step" and e.get("tick") and e["text"], n, timeout=26)
            print("unmuted", after["text"], after["style"], flush=True)
            assert after["impulse"]["pressure"] < 0.001
            for s in sess.values():
                s.close()
        finally:
            browser.close()
    relevant = ("happy", "sad", "lonely", "company", "event", "muted", "link")
    selected = [kind for key in relevant for kind in results[key]["kinds"]]
    controls = dict(
        contextual_majority=selected.count("resonance") > selected.count("wander"),
        contrast_spoken=any(
            v["sources"] == [1, 3]
            and all(w in v["text"] for w in ("炒面", "煎饼"))
            and "豆花" not in v["text"]
            for v in results["two"]["sent"]
        ),
        linked=any(
            a["action"] == "bridge"
            and a["sources"] == [1, 3]
            and all(w in a["summary"] for w in ("何芳", "炒面", "煎饼"))
            for a in results["link"]["associations"]
        ),
        same_mood_different_permission=len(results["sad"]["sent"]) > 0,
        lonely=any(v["style"] == "impulse" for v in results["lonely"]["sent"]),
        meal=any("炒年糕" in v["text"] and v["sources"] == [1] for v in results["event"]["sent"]),
        company=len(results["company"]["sent"]) > 1,
        no_duplicate_small_questions=sum(
            "小事" in v["text"] or "很小" in v["text"] for v in results["company"]["sent"]
        )
        < 2,
    )
    report = dict(
        source=digest(Path(__file__)),
        port=port,
        scope="Local synthetic dialogues. Wall time, active browser, no personal profiles or journal. Movement and silence checked separately from wording quality.",
        offline_before=first,
        offline_after=second,
        unmuted=dict(text=after["text"], style=after["style"]),
        controls=controls,
        results=results,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    if not all(controls.values()):
        raise RuntimeError(controls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
