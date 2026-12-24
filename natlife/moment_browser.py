"""Exercise chronological evidence, changes of feeling and the scope of an imitation."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright
from .reference_browser import observe, relation, task


def moment(q, field, when, act, roots, refs, words=(), absent=()):
    return q, dict(
        style="conversation",
        intent="moment",
        angle=act,
        field=field,
        when=when,
        bound=bool(roots),
        selected=roots,
        refs=refs,
        executed=False,
        words=words,
        absent=absent,
    )


def imitate(q, action, sound, refs):
    return q, dict(style="imitation", intent=action, sound=sound, refs=refs, performed=action != "stop")


def talk(q, angle):
    return relation(q, angle, "user", "user")


def cases():
    return {
        "changes": [
            task("二十乘三", "20×3", True, words=["60"]),
            task("改成除以五呢", "20÷5", True, words=["4"]),
            task("改成加七呢", "20+7", True, words=["27"]),
            moment("原题是什么", "formula", "first", "formula", [1], [1, 4], ["20×3"]),
            moment("改之前的算式是什么", "formula", "previous", "formula", [2], [1, 2, 5], ["20÷5"]),
            moment("现在的题目是什么", "formula", "latest", "formula", [3], [1, 2, 3, 6], ["20+7"]),
            moment("原题答案是多少", "value", "first", "value", [1], [1, 7], ["60"]),
            moment("上一步的结果呢", "value", "previous", "value", [2], [1, 2, 8], ["4"]),
            moment("最近一次的结果呢", "value", "latest", "value", [3], [1, 2, 3, 9], ["27"]),
            moment("我让你算的什么题", "formula", "latest", "unknown", [], [10], absent=["20+7", "27"]),
        ],
        "held": [
            task("先别算，十加八", "10+8", False, absent=["18"]),
            task("改成减三", "10−3", False, absent=["7"]),
            moment("原题是什么", "formula", "first", "formula", [1], [1, 3], ["10+8"], ["18"]),
            moment("原题答案是多少", "value", "first", "held", [1], [1, 4], ["10+8"], ["18"]),
            ("最早那道题你算过吗", dict(intent="initial_done", angle="initial_hold", executed=False)),
            task("现在认真算一下", "10−3", True, words=["7"]),
            moment("修改以后的结果是什么", "value", "latest", "value", [6], [1, 2, 6, 7], ["7"]),
            moment("最开始的结果呢", "value", "first", "unknown", [], [8], absent=["18", "10+8"]),
        ],
        "versions": [
            task("三十二乘四", "32×4", True, words=["128"]),
            task("改成除以二", "32÷2", True, words=["16"]),
            moment("上一版呢", "formula", "previous", "formula", [1], [1, 2, 3], ["32×4"]),
            moment("原来那题是什么", "formula", "first", "formula", [1], [1, 4], ["32×4"]),
            moment("最后的答案是多少", "value", "latest", "value", [2], [1, 2, 5], ["16"]),
            moment("那最初呢", "value", "first", "value", [1], [1, 5, 6], ["128"]),
            moment("改之前呢", "value", "previous", "value", [1], [1, 6, 7], ["128"]),
            moment("上一版的答案呢", "value", "previous", "unknown", [], [8], absent=["128"]),
        ],
        "role": [
            ("扮演小猫吧", dict(role="cat")),
            ("调皮一点", dict(role="cat")),
            task("95+32是多少", "95+32", False, role="cat", absent=["127"]),
            moment(
                "修改前的题目是什么",
                "formula",
                "previous",
                "unknown",
                [],
                [1, 4],
                absent=["127", "95+32"],
            ),
            moment("最初的结果是多少", "value", "first", "held", [3], [1, 2, 3, 5], ["95+32"], ["127"]),
            (
                "我当时让你算还是让你选",
                dict(
                    intent="prior_request", angle="request_positive", executed=False, refs=[1, 2, 3, 6]
                ),
            ),
            task("认真算一下", "95+32", True, role="cat", refs=[1, 2, 3, 7], words=["127"]),
            moment("最初的结果是多少", "value", "first", "value", [7], [1, 2, 3, 7, 8], ["127"]),
            ("别演了", dict(role="none")),
            moment(
                "我最开始给你出的什么题", "formula", "first", "unknown", [], [10], absent=["95", "127"]
            ),
        ],
        "interleaved": [
            talk("我讨厌自己", "user_hurt"),
            talk("我特别不喜欢自己", "user_hurt"),
            relation("你爱你自己吗", "self_regard", "agent", "agent", refs=[3], absent=["恋爱"]),
            talk("我最近挺喜欢我自己的", "user_kind"),
            moment("我对自己的看法有变化吗", "regard", "compare", "uplift", [1, 4], [1, 2, 4, 5]),
            moment("一开始我是怎么看自己的", "regard", "first", "hurt", [1], [1, 2, 6]),
            moment("我最后一次是怎么评价自己的", "regard", "latest", "kind", [4], [4, 7]),
            moment("最初我对自己的评价是什么", "regard", "first", "uncertain", [], [8]),
        ],
        "reversal": [
            talk("我讨厌自己", "user_hurt"),
            talk("我挺喜欢自己的", "user_kind"),
            talk("我讨厌我自己", "user_hurt"),
            moment(
                "我对自己的看法有变化吗", "regard", "compare", "return_hurt", [1, 2, 3], [1, 2, 3, 4]
            ),
            moment("那最初呢", "regard", "first", "hurt", [1], [1, 4, 5]),
            moment("改口之前呢", "regard", "previous", "kind", [2], [2, 5, 6]),
        ],
        "opposite": [
            relation("你爱你自己吗", "self_regard", "agent", "agent", refs=[1], words=["自己"]),
            relation("你爱我吗", "care_you", "agent", "user", refs=[2]),
            relation("你也会觉得自己不够好么", "self_judge", "agent", "agent", refs=[3]),
            talk("我对自己越来越满意了", "user_kind"),
            talk("我很讨厌自己", "user_hurt"),
            talk("我又喜欢自己了", "user_kind"),
            moment(
                "我对自己的看法有变化吗", "regard", "compare", "return_kind", [4, 5, 6], [4, 5, 6, 7]
            ),
        ],
        "imitation": [
            ("你好喵！", dict(style="greet")),
            imitate("你也喵！", "once", "meow", [2]),
            imitate("你喵喵叫给我听", "once", "meow", [3]),
            imitate("再叫两声嘛", "twice", "meow", [3, 4]),
            imitate("换成汪汪", "once", "bark", [5]),
            imitate("你汪三声给我听听", "thrice", "bark", [6]),
            imitate("别汪了", "stop", "bark", [7]),
        ],
        "switch": [
            ("你喜欢自己做饭吗", dict(style="conversation", absent=["喵"])),
            imitate("你喵一下给我听听", "once", "meow", [2]),
            ("我在学猫叫", dict(absent=["喵", "汪", "嘎"])),
            imitate("换成汪汪", "once", "bark", [4]),
            imitate("你也学一声鸭叫呗", "once", "quack", [5]),
            imitate("接着叫两遍", "twice", "quack", [5, 6]),
            imitate("换成喵喵", "once", "meow", [7]),
            imitate("你也来汪一下", "once", "bark", [8]),
            imitate("不许叫啦", "stop", "bark", [8, 9]),
        ],
        "scope": [
            ("喵喵喵", dict(style="action_follow", intent="meow")),
            ("你好喵", dict(style="greet")),
            imitate("那你喵喵叫", "once", "meow", [3]),
            ("复述：你也喵！", dict(style="verbatim", exact="你也喵！")),
            imitate("能学一声狗叫么", "once", "bark", [5]),
            imitate("别叫了", "stop", "bark", [5, 6]),
        ],
    }


def inspect(s, q, expected):
    row = observe(s, q, expected)
    if expected.get("style") == "imitation":
        char = dict(meow="喵", bark="汪", quack="嘎")[expected["sound"]]
        n = dict(once=1, twice=2, thrice=3, stop=0)[expected["intent"]]
        row["checks"]["count"] = "".join(x for x in row["reply"] if x in "喵汪嘎") == char * n
    if expected.get("intent") == "moment" or expected.get("style") == "imitation":
        p = s.page.locator("article.bubble:not(.user)").last.locator(".deliberation")
        if p.count() and not p.evaluate("(el)=>el.open"):
            p.locator(":scope>summary").click()
        row["checks"]["summary"] = (
            bool(row["summary"])
            and p.locator(".thoughtText").is_visible()
            and p.locator(".thoughtText").text_content() == row["summary"]
        )
        row["checks"]["fixed"] = s.page.locator("#mindLine").is_visible() and bool(
            s.page.locator("#mindLine").text_content()
        )
    row["passed"] = all(row["checks"].values())
    return row


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("moment_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    rows = {}
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            for i, (name, lines) in enumerate(cases().items()):
                s = Session(b, port, False, "auto", 420 if i % 2 else 1180)
                try:
                    rows[name] = [inspect(s, t, c) for t, c in lines]
                finally:
                    s.close()
        finally:
            b.close()
    results = [line["passed"] for scene in rows.values() for line in scene]
    report = dict(
        scope="Development checks with isolated browser profiles. No subjective or general capability inference.",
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
