"""Isolated browser verification of scene roles and short term recall."""

import argparse
import json
from pathlib import Path

from .word_adjustment_browser import ROOT, Session, digest, inspect, sync_playwright


def conversations():
    role = ("请扮演一只小猫", dict(role="cat"))

    def share(text, angle, refs, **props):
        return text, dict(
            intent="sharing", angle=angle, refs=refs, performed=False, scene_only=True, **props
        )

    return dict(
        offer=[
            role,
            ("小猫喜欢吃什么呀", dict(contains="小鱼干")),
            share("我也要吃！", "offer", [1, 2, 3], contains="小鱼干", owner="guest", phase="offered"),
            share(
                "呜呜呜为什么不给我吃",
                "soothe",
                [1, 2, 3, 4],
                tone="upset",
                phase="offered",
                evidence="为什么没分给你吃",
            ),
            share("刚才是谁分给谁吃的", "prepared", [1, 2, 4, 5], contains="小鱼干"),
            share("可是我还没拿到", "remind", [1, 2, 4, 6], phase="offered"),
            share("我拿到了", "enjoy", [1, 2, 6, 7], phase="taken"),
            share("刚才谁收到了吃的", "received", [1, 2, 7, 8], phase="taken", contains="小鱼干"),
            (
                "我可以吃巧克力吗",
                dict(intent="inquiry", angle="for_guest", owner="guest", contains="巧克力"),
            ),
        ],
        polarity=[
            role,
            ("你喜欢吃什么", dict(contains="小鱼干")),
            share("我喂你吃山楂糕", "accept", [1, 3], owner="host", contains="山楂糕", phase="given"),
            share("刚才谁喂谁吃", "gift", [1, 3, 4], contains="山楂糕"),
            share("我也想吃一口", "offer", [1, 3, 5], owner="guest", phase="offered"),
            share("算了我不吃了", "stop", [1, 3, 5, 6], phase="declined"),
            share("刚才你分给我什么了", "identify", [1, 3, 6, 7], contains="山楂糕"),
        ],
        quoted=[
            role,
            ("你最爱吃啥", dict(contains="小鱼干")),
            ("复述：我也要吃！", dict(exact="我也要吃！")),
            share("你刚才分给我了吗", "unshared", [1, 2, 4], phase="mentioned"),
            ("退出角色", dict(role="none")),
            share("我也要吃！", "which", [6], reference="unknown"),
        ],
        attribution=[
            ("我想听你给点建议", dict(quiet=False)),
            ("阿兰告诉我她不想听建议", dict(intent="support", refs=[2])),
            ("她想听建议吗", dict(intent="support", refs=[2, 3])),
            ("小张说他想听建议", dict(intent="support", refs=[4])),
            ("阿兰需要我给建议吗", dict(intent="support", refs=[2, 5])),
            ("小张想不想听意见", dict(intent="support", refs=[4, 6])),
            ("她想要我怎么回应", dict(intent="support", refs=[7])),
            ("那我想要什么回应", dict(intent="support", refs=[1, 8])),
        ],
        repair=[
            ("你好呀", dict(quiet=False)),
            ("你你个笨蛋", dict(angle="jab")),
            ("我又没给你起名", dict(angle="name_dispute")),
            ("你是谁", dict(contains="N1")),
            ("你好聪明", dict(angle="ability")),
            ("你真可爱", dict(angle="cute")),
            ("我刚才夸你什么", dict(angle="recall_cute", refs=[6, 7])),
            ("不是在夸你", dict(angle="apology", refs=[6, 7, 8])),
            ("我刚才夸了你什么", dict(angle="unknown", refs=[9])),
        ],
        channels=[
            role,
            ("好可爱的小猫呀", dict(angle="cute")),
            ("你刚才说什么", dict(angle="said_host", refs=[1, 2, 3])),
            ("上一句我说了什么", dict(angle="said_guest", refs=[3, 4], contains="你刚才说什么")),
            ("你爱吃什么", dict(contains="小鱼干")),
            share("我也想尝点", "offer", [1, 5, 6], contains="小鱼干"),
            ("我刚刚说了什么", dict(angle="said_guest", refs=[6, 7], contains="我也想尝点")),
            ("所以你刚才说了啥", dict(angle="said_host", refs=[6, 7, 8])),
        ],
        recovery=[
            role,
            ("你最喜欢吃什么呀", dict(contains="小鱼干")),
            share("我能吃一点吗", "offer", [1, 2, 3]),
            share("我也想吃一份", "again", [1, 2, 3, 4]),
            ("刚才你说了什么", dict(angle="said_host", refs=[1, 2, 3, 4, 5])),
            share("我没有拿到啊", "remind", [1, 2, 4, 6], phase="offered"),
            share("我已经拿到啦", "enjoy", [1, 2, 6, 7], phase="taken"),
            ("你可以吃榴莲吗", dict(intent="inquiry", angle="for_host", contains="榴莲")),
            ("你也喵！", dict(contains="喵")),
            ("你说什么来着", dict(angle="said_host", refs=[1, 9, 10])),
        ],
    )


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("word_sharing_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    results = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (name, items) in enumerate(conversations().items()):
                session = Session(browser, port, False, "auto", 420 if i % 2 else 1180)
                try:
                    results[name] = inspect(session, items)
                    turns = [e for e in session.events if e.get("type") == "step" and e.get("input")]
                    if [e["input"] for e in turns] != [text for text, _ in items]:
                        raise AssertionError("unexpected turn alignment")
                    for j, row in enumerate(results[name]):
                        checks = (turns[j].get("deliberation") or {}).get("checks", [])
                        row["checks"] = checks
                        if row["expected"].get("tone") == "upset" and not any(
                            "委屈" in s for s in checks
                        ):
                            row["passed"] = False
                            row["errors"].append("missing affect evidence")
                        op = row["operation"]
                        if op.get("angle") == "said_host" and (
                            not j or results[name][j - 1]["reply"] not in row["reply"]
                        ):
                            row["passed"] = False
                            row["errors"].append("unfaithful quote")
                        if op.get("intent") in {"inquiry", "support", "sharing", "appraisal"} and (
                            not row["summary"] or "未能完整复核" in row["summary"]
                        ):
                            row["passed"] = False
                            row["errors"].append("summary")
                    if name in ("offer", "recovery"):
                        session.page.screenshot(
                            path=str(ROOT / "adapters" / (tag + "_" + name + ".png"))
                        )
                finally:
                    session.close()
        finally:
            browser.close()
    flags = [row["passed"] for rows in results.values() for row in rows]
    src = [
        Path(__file__).name,
        "word_adjustment_browser.py",
        "word_sharing_session.py",
        "word_sharing_binding.py",
        "word_inquiry_session.py",
        "reception_session.py",
        "reception_binding.py",
        "reception_appraisal_session.py",
        "joint_session.py",
        "word_use_session.py",
        "initiative_runtime.py",
        "dialogue_web.py",
        "impulse_session.py",
        "deliberation.py",
    ]
    report = dict(
        scenes=results,
        sources={k: digest(ROOT / k) for k in src},
        weights={
            k: digest(ROOT / "adapters" / ("n1_" + k + ".pt"))
            for k in (
                "word_sharing_commit",
                "word_sharing_context",
                "reception_appraisal_interactions",
                "word_inquiry_transfer",
                "word_inquiry_addresses",
                "affective_reception_questions",
                "affective_reception",
            )
        },
        total=len(flags),
        passed=sum(flags),
        scope="Isolated sessions with automatic messages disabled. Repeats development failures and measures recall provenance, attribution, candidate selection and user floor. Surface meaning needs review.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    print(sum(flags), len(flags), flush=True)
    if not all(flags):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
