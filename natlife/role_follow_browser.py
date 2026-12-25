"""Keep real pages idle, record all deliveries, inspect their sources and UI.

No forced clock, artificial idle ticks, resetting the RNG, or retrying for
a particular wording. An independent seed sweep tests the output distribution.
"""

import argparse
from pathlib import Path
from time import monotonic

from .reactivation_browser import Session, sync_playwright
from .role_follow_fit import NAME, ROOT, digest, write_report


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("role_follow_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    trials = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            same = ["嗨呀", "你叫什么", "可以扮演一只小猫吗", "我爱你"]
            prompts = [same] * 4 + [
                ["请扮演一只小猫", "我想安静一会儿，先别说话"],
                ["扮演小猫", "我喜欢吃蛋挞"],
                ["你扮演小猫", "我今天有点难过"],
            ]
            sessions = []
            for j, qs in enumerate(prompts):
                s = Session(browser, port, True, "auto", 417 if j % 2 else 1100)
                sessions.append(s)
            for index in range(4):
                for s, qs in zip(sessions, prompts, strict=True):
                    n = index + len(qs) - 4
                    if n >= 0:
                        s.say(qs[n])
                if index == 2:
                    sessions[0].page.wait_for_timeout(3850)
            start = monotonic()
            sessions[0].page.wait_for_timeout(36000)
            for j, (s, qs) in enumerate(zip(sessions, prompts, strict=True)):
                steps = [x for x in s.events if x["type"] == "step"]
                last = max(i for i, x in enumerate(steps) if x.get("input"))
                turns = [x for x in steps if x.get("input")]
                active = [x for x in steps[last + 1 :] if x.get("voluntary")]
                t = len(qs)
                errors = []
                if [x["input"] for x in turns] != qs or any(x.get("role") != "cat" for x in turns[-2:]):
                    errors.append("role")
                if j < 4 and not any(
                    (x.get("role_review") or x.get("operation") or {}).get("attention") == "affection"
                    for x in steps[last + 1 :]
                ):
                    errors.append("no affinity read")
                if any("毛线" in x["text"] or "换你藏" in x["text"] for x in steps):
                    errors.append("invented game")
                for x in active:
                    op = x.get("operation") or {}
                    if op.get("event") != "role_follow" or op["origin"] != t:
                        errors.append("wrong origin")
                    if j < 4 and (op.get("motive") != "warmth" or x.get("sources") != [3, 4]):
                        errors.append("affection")
                    if j in (4, 5):
                        errors.append("uninvited")
                    if j == 6 and op.get("motive") != "listen":
                        errors.append("mood")
                    if not (
                        x["text"] in s.page.locator("body").inner_text()
                        and (x.get("deliberation") or {}).get("summary")
                    ):
                        errors.append("not displayed")
                if len(active) > 1:
                    errors.append("repeated")
                mindful = [x for x in s.events if x["type"] == "awareness" and x.get("turn") == t]
                if not mindful or any(x.get("kind") == "error" for x in mindful):
                    errors.append("idle stream")
                if s.errors or not s.page.locator("#mindLine").is_visible():
                    errors.append("ui")
                records = [
                    {
                        k: x.get(k)
                        for k in (
                            "input",
                            "text",
                            "role",
                            "style",
                            "operation",
                            "sources",
                            "voluntary",
                            "role_review",
                            "thought_step",
                            "timing_cue",
                        )
                    }
                    for x in steps
                ]
                rec = dict(
                    steps=records,
                    monitor=round(monotonic() - start, 2),
                    checks=len(mindful),
                    sends=len(active),
                    errors=errors,
                )
                print(j, len(mindful), len(active), errors, flush=True)
                trials.append(rec)
                s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_tab" + str(j) + ".png")))
                s.close()
        finally:
            browser.close()
    passed = sum(not r["errors"] for r in trials)
    src = (
        "role_follow_session.py",
        "initiative_runtime.py",
        "impulse_session.py",
        "deliberation.py",
        "dialogue_web.py",
        Path(__file__).name,
    )
    write_report(
        dst,
        dict(
            weights=digest(ROOT / "adapters" / (NAME + ".pt")),
            sources={k: digest(ROOT / k) for k in src},
            sessions=trials,
            passed=passed,
            scope="Seven isolated browser sessions. Real time, automatic mode, no forced delivery. A silent idle period counts as valid if checked. Inspect individual deliveries in addition to pass count.",
        ),
    )
    if passed != len(trials):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--port", required=True, type=int)
    run(**vars(p.parse_args()))
