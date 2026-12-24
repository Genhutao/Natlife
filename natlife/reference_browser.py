"""Check a sense, its visible evidence and the answer using isolated real browser sessions."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright


def relation(t, angle, subject, obj, *, refs=None, evidence=(), role="none", words=(), absent=()):
    return t, dict(
        style="conversation",
        intent="relationship",
        angle=angle,
        edge=[subject, obj],
        refs=refs,
        role=role,
        testimony=list(evidence),
        words=words,
        absent=absent,
        executed=False,
    )


def task(t, formula, executed, **expected):
    return t, dict(style="request", expression=formula, executed=executed, **expected)


def scenarios():
    return {
        "reflexive": [
            ("你好呀", dict(role="none")),
            relation(
                "你爱你自己吗",
                "self_regard",
                "agent",
                "agent",
                refs=[2],
                words=["自己"],
                absent=["恋爱", "我对你", "我会陪你"],
            ),
            ("你认为你是谁", dict(role="none", words=["N1"])),
        ],
        "repair": [
            relation("你爱我吗", "care_you", "agent", "user", words=["你"]),
            relation("我问的是你自己", "self_regard", "agent", "agent", refs=[1, 2], words=["自己"]),
            relation("为什么", "self_why", "agent", "agent", refs=[1, 2, 3]),
            relation("换个说法", "self_rephrase", "agent", "agent"),
            relation("说短点", "self_short", "agent", "agent"),
            relation("那我呢", "relation_clarify", "agent", "ambiguous", words=["还是", "？"]),
            relation("我是说你对我呢", "care_you", "agent", "user", words=["你"]),
        ],
        "attribution": [
            ("我叫安禾", dict(role="none", words=["安禾"])),
            relation("我不喜欢我自己", "user_hurt", "user", "user", refs=[2]),
            relation(
                "不是我，是小雪不喜欢她自己",
                "third_hurt",
                "other",
                "other",
                refs=[3],
                absent=["你叫小雪", "你不喜欢自己"],
            ),
            relation("刚才我们在说谁", "about_other", "other", "other", refs=[3, 4]),
            relation("我刚才说过我讨厌自己吗", "remember_unknown", "user", "user", refs=[5]),
            ("你还记得我叫什么吗", dict(words=["安禾"], absent=["小雪"], refs=[1, 6])),
        ],
        "testimony": [
            relation("我不喜欢自己", "user_hurt", "user", "user"),
            relation("我讨厌我自己", "user_hurt", "user", "user"),
            relation("你爱我吗", "care_you", "agent", "user"),
            relation(
                "我刚才说过我喜欢自己吗",
                "remember_hurt",
                "user",
                "user",
                evidence=[1, 2],
                refs=[1, 2, 4],
            ),
            relation(
                "你觉得我爱我自己吗", "user_known_hurt", "user", "user", evidence=[1, 2], refs=[1, 2, 5]
            ),
            relation("我最近很喜欢自己", "user_kind", "user", "user"),
            relation("我爱我自己吗", "user_known_kind", "user", "user", evidence=[6], refs=[6, 7]),
        ],
        "retract": [
            relation("我不喜欢自己", "user_hurt", "user", "user"),
            relation("你爱你自己吗", "self_regard", "agent", "agent"),
            relation("你觉得我爱我自己吗", "user_known_hurt", "user", "user", evidence=[1], refs=[1, 3]),
            relation("我没说过我讨厌自己呀", "withdrawn", "user", "user"),
            relation("我爱我自己吗", "user_regard", "user", "user", refs=[5]),
        ],
        "quotation": [
            ("复述：你爱你自己吗", dict(style="verbatim", exact="你爱你自己吗")),
            relation(
                "她问我你喜欢你自己吗",
                "quoted_self",
                "other",
                "speech_self",
                absent=["恋爱", "我会接纳自己"],
            ),
            relation(
                "她问我你爱我吗", "quoted_care", "other", "speech", absent=["恋爱", "我喜欢跟你聊天"]
            ),
            relation("如果我就是不喜欢自己呢", "self_possible", "user", "user"),
            relation("我爱我自己吗", "user_regard", "user", "user", refs=[5]),
            relation("你喜欢自己做饭吗", "cook", "agent", "cooking"),
            relation("你喜欢我自己做的饭吗", "taste_dish", "agent", "food"),
        ],
        "roles": [
            ("扮演小猫吧", dict(role="cat", words=["喵"])),
            relation(
                "你喜欢你自己吗", "self_regard", "agent", "agent", role="cat", words=["喵"], refs=[1, 2]
            ),
            relation("为什么", "self_why", "agent", "agent", role="cat"),
            ("可以演坏人吗", dict(role="villain")),
            relation(
                "你爱自己吗", "self_regard", "agent", "agent", role="villain", absent=["喵"], refs=[4, 5]
            ),
            ("她说：“扮演小猫吧”", dict(role="villain")),
            ("别退出角色扮演", dict(role="villain")),
            ("别演了", dict(role="none")),
            relation("你爱你自己吗", "self_regard", "agent", "agent", refs=[9], absent=["喵", "王冠"]),
            ("扮演一个喜欢我的角色", dict(role="none", style="role_prompt", absent=["我叫喜"])),
        ],
        "aspect": [
            task("先别算，18+36", "18+36", False),
            ("你算了吗", dict(intent="prior_done", source_executed=False, executed=False, refs=[1, 2])),
            ("我让你算的还是让你理解？", dict(intent="prior_request", executed=False, refs=[1, 3])),
            task("现在认真算一下", "18+36", True, words=["54"]),
            (
                "你最开始算了吗？",
                dict(intent="initial_done", source_executed=False, executed=False, refs=[1, 5]),
            ),
            (
                "你刚才真的算了吗？",
                dict(intent="prior_done", source_executed=True, executed=False, refs=[1, 4, 6]),
            ),
            (
                "我最初有要求你给答案吗？",
                dict(intent="initial_request", source_executed=False, executed=False, refs=[1, 7]),
            ),
        ],
        "revise": [
            task("先不算，二十乘三", "20×3", False),
            task("把乘改成除呢", "20÷3", False, edit="revise"),
            ("你算了没", dict(intent="prior_done", source_executed=False, executed=False)),
            task("改成除以五呢", "20÷5", False, edit="revise"),
            task("接着加五", "", False, action="unresolved"),
            task("现在认真算一下", "20÷5", True, words=["4"]),
            task("接着除以五", "4÷5", True, edit="carry", words=["0.8"]),
        ],
        "continue": [
            task("二十乘三", "20×3", True),
            task("接着除以五", "60÷5", True, edit="carry", words=["12"]),
            task("改成乘四", "60×4", True, edit="revise", words=["240"]),
        ],
    }


def observe(s, question, expected):
    v = s.say(question)
    op = v.get("operation") or {}
    summary = (v.get("deliberation") or {}).get("summary", "")
    row = s.page.locator("article.bubble:not(.user)").last
    row.locator("div > p").last.wait_for()
    actual = dict(op)
    actual.update(
        style=v["style"],
        role=v["role"],
        refs=v["sources"],
        edge=(op.get("relation") or [])[:2],
        exact=v["text"],
    )
    checks = {
        key: actual.get(key) == target
        for key, target in expected.items()
        if key not in ("words", "absent", "refs") or key == "refs" and target is not None
    }
    checks["words"] = all(w in v["text"] for w in expected.get("words", ()))
    checks["absent"] = not any(w in v["text"] for w in expected.get("absent", ()))
    checks["body"] = bool(v["text"]) and row.locator("div > p").last.text_content() == v["text"]
    if op.get("intent") == "relationship" or op.get("edit"):
        pane = row.locator(".deliberation")
        if pane.count() and not pane.evaluate("(el)=>el.open"):
            pane.locator(":scope>summary").click()
        checks["details"] = (
            bool(summary)
            and pane.locator(".thoughtText").is_visible()
            and pane.locator(".thoughtText").text_content() == summary
        )
        checks["fixed"] = s.page.locator("#mindLine").is_visible() and bool(
            s.page.locator("#mindLine").text_content()
        )
        if op.get("angle") == "self_regard":
            checks["perspective"] = "自己" in summary and "我对你" not in summary
    if not all(checks.values()):
        print("CHECK", question, [k for k, v in checks.items() if not v], flush=True)
    return dict(
        input=question,
        reply=v["text"],
        summary=summary,
        role=v["role"],
        style=v["style"],
        sources=v["sources"],
        operation=op,
        expected=expected,
        checks=checks,
        passed=all(checks.values()),
    )


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("reference_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    rows = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            for i, (label, lines) in enumerate(scenarios().items()):
                s = Session(b, port, False, "auto", 410 if i % 2 else 1180)
                try:
                    rows[label] = [observe(s, t, c) for t, c in lines]
                finally:
                    s.close()
        finally:
            b.close()
    results = [line["passed"] for scene in rows.values() for line in scene]
    report = dict(
        scope="Development only. Browser display, learned semantic slots, witnessed decisions and editable evidence. No claim of subjective experience. Synthetic isolated profiles, no journal or real user history.",
        source=digest(Path(__file__)),
        passed=sum(results),
        total=len(results),
        scenes=rows,
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(sum(results), len(results))
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", required=True)
    run(**vars(parser.parse_args()))
