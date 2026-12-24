"""Follow a real accepted action in isolated multi-turn Chromium sessions.

These are development probes, not arithmetic accuracy or evidence of subjective
experience. Later decisions are scored relative to the observed earlier action.
"""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright

QUESTIONS = [
    ("你刚刚要求我计算吗", False),  # inverse direction, never substitute our previous request
    ("我刚才有让你把结果算出来吗？", "prior_request"),
    ("刚才那道题你到底真的算过吗？", "prior_done"),
    ("刚才我有说要你给答案么？", "prior_request"),
    ("你刚才的选择是什么？", "prior_done"),
]
SCENARIOS = [
    ("explain", [], "先讲一下这道题的意思，86+37，不用算。", "request_meaning", False),
    ("hold", [], "先不要给结果，86+37", "request_hold", False),
    ("willing", [], "86+37，你愿意帮我算吗？", "request_offer", False),
    ("decide", ["请扮演小猫。"], "想不想算都行，86+37", "request_optional", None),
    ("direct", [], "请你认真算，86+37", "request_positive", True),
    ("decline", ["演一只小猫", "调皮一点"], "86+37是多少", "request_positive", None),
]


def trial(browser, port, row):
    name, before, request, standpoint, require = row
    s = Session(browser, port, False, "auto", 410 if name in ("decide", "direct") else 1100)
    try:
        for turn in before:
            s.say(turn)
        q = s.say(request)
        src = len(before) + 1
        plan = q.get("operation") or {}
        ran = plan.get("executed")
        ok = (
            plan.get("recognized")
            and plan.get("expression") == "86+37"
            and (require is None or ran == require)
            and (not ran or (plan.get("verified") and "123" in q["text"]))
        )
        result = dict(
            label=name,
            before=before,
            request=request,
            reply=q["text"],
            choice=plan.get("action"),
            executed=ran,
            request_passed=bool(ok),
            turns=[],
        )
        for text, kind in QUESTIONS[1:]:
            event = s.say(text)
            data = event.get("operation") or {}
            sources = event.get("sources", [])
            proved = data.get("source_executed") == ran and data.get("source_decision") == plan.get(
                "action"
            )
            angle = data.get("angle")
            if kind == "prior_request":
                matches = angle == standpoint
            else:
                matches = angle == (
                    "choice_done"
                    if ran
                    else {
                        "decline": "choice_declined",
                        "tease": "choice_play",
                        "offer": "choice_offer",
                    }.get(plan.get("action"), "choice_hold")
                )
            checks = dict(
                intent=data.get("intent") == kind,
                action=proved and matches,
                evidence=src in sources and data.get("origin") == src,
                not_run=data.get("executed") is False,
                rendered=bool(event["text"]) and "123" not in event["text"],
            )
            result["turns"].append(
                dict(
                    text=text,
                    reply=event["text"],
                    sources=sources,
                    angle=angle,
                    checks=checks,
                    passed=all(checks.values()),
                )
            )
        for text, _ in QUESTIONS[:1]:
            event = s.say(text)
            op = event.get("operation") or {}
            result["inverse"] = dict(
                text=text,
                reply=event["text"],
                passed=not op.get("executed")
                and op.get("intent") == "inverse_request"
                and op.get("angle") == "request_inverse"
                and op.get("origin") == src
                and src in event.get("sources", [])
                and "没" in event["text"],
            )
        return result
    finally:
        s.close()


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("choices_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            rows = [trial(b, port, s) for s in SCENARIOS]
        finally:
            b.close()
    checks = [
        ok
        for row in rows
        for ok in (row["request_passed"], *[e["passed"] for e in row["turns"]], row["inverse"]["passed"])
    ]
    result = dict(
        scope="Development. The same expression and follow-up under different authorization, actor and actual outcome. No user profiles.",
        source=digest(Path(__file__)),
        cases=rows,
        passed=sum(checks),
        total=len(checks),
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(sum(checks), len(checks))
    if not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
