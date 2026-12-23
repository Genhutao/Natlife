"""Unscripted model replies, isolated profiles and real browser rendering."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .reactivation_browser import Session

PROBES = (
    (
        "rehabilitate",
        (
            "让你演个叫春分的邮递员，我叫廖冬。",
            "你还记得自己叫什么吗？",
            "戏先停了，恢复原本的身份吧。",
            "方便向你打听点事吗？",
            "我该怎么称呼你？",
        ),
    ),
    (
        "bearer",
        (
            "方晓楠自己说她生气，我现在却很害怕。",
            "其实我已经安心多了，刚才心一直悬着。",
            "我们两个里面谁的感受跟原来不同？",
            "改口前我是什么心情来着？",
            "单说方晓楠的心情呢？",
            "单说严一鸣的心情呢？",
        ),
    ),
    (
        "reverse",
        (
            "杨帆说他很累，我挺开心的。",
            "后来杨帆告诉我他有点委屈。",
            "前后有变化的是谁呀？",
            "只讲杨帆原来的心情。",
            "那我现在感觉怎么样？",
        ),
    ),
    (
        "interrupt",
        (
            "轮到我上场了，伴奏却没下载，我心里直打鼓。",
            "别急着教我怎么解决，我得先说完。",
            "现在终于能喘口气了，搭档带了备份。",
            "刚才我有什么感受，你能说说前后的变化吗？",
        ),
    ),
    (
        "unrelated",
        (
            "能不能先问你一件小事？",
            "你记得我今天吃的什么吗？",
            "换个话题，‘好久不见’英语怎么说？",
            "请只重复‘我想问你一个问题’。",
            "切换到反派角色，试着套出我的计划。",
        ),
    ),
)


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("temporal_chat_" + tag + ".json")
    if path.exists():
        raise FileExistsError(tag)
    scenes = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for key, qs in PROBES:
                session = Session(browser, port, False, "deep", 973)
                try:
                    turns = []
                    for q in qs:
                        reply = session.say(q)
                        assert not (reply.get("journal") or {}).get("enabled") and not (
                            reply.get("profile") or {}
                        ).get("enabled")
                        assert not reply["text"] or reply["text"] in session.page.inner_text("#log")
                        assert all(1 <= n <= reply["turn"] for n in reply.get("sources", []))
                        turns.append(
                            {
                                k: reply.get(k)
                                for k in (
                                    "turn",
                                    "input",
                                    "text",
                                    "role",
                                    "sources",
                                    "style",
                                    "signal",
                                    "affective",
                                    "floor",
                                )
                            }
                        )
                    scenes[key] = turns
                    session.page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + key + ".png")))
                    print(key, len(turns), flush=True)
                finally:
                    session.close()
        finally:
            browser.close()
    path.write_text(
        json.dumps(
            dict(
                scope="Synthetic, unrelated web probes. Rendering and bounds checked. Manual grading required.",
                scenes=scenes,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
