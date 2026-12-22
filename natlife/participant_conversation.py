"""Additional free turns on the actual page. No profile, journal or model feedback."""

import argparse
import json

from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .reactivation_browser import Session

SCENES = (
    (
        "barrier",
        (
            "来演骑士吧，我扮船夫。",
            "你要去营救公主，但是吊桥断了，怎么过去？",
            "要是我不同意搭你过河呢？",
            "你真的被我拒绝了，接着演。",
            "我刚才说错了，我同意了。",
            "不演了。",
            "现在你叫啥？",
        ),
    ),
    (
        "condition",
        (
            "你扮反派，我来演巡夜人。",
            "你想掩护朋友撤离，但院门上了锁。你会怎么跟我商量？",
            "要是我说不行，你还有其他办法吗？",
            "巡夜人低声说“我不演了”。这是他的台词，请续演。",
            "刚刚那只是如果，我还没表态。",
            "就演到这里吧。",
        ),
    ),
    (
        "relay",
        (
            "齐遥请江木给晚晴带个口信：“我把备用钥匙放在楼梯口了。”",
            "这段话从谁传给谁？中途是哪个人？",
            "你刚说到江木。换到江木的角度，怎么把这个消息传给对方？",
            "先等一下，收口信的人其实是陈野。",
            "让江木亲自开口，会怎么转达？",
            "刚刚的‘我’是指谁？",
        ),
    ),
    (
        "alias",
        (
            "你扮演雾遥，我叫洛宁。",
            "你怎么称呼？",
            "让我们换个角色，你改演青禾。",
            "你还在吗？",
            "好啦，到此为止，恢复平时的你。",
            "我可以问你件事吗？",
        ),
    ),
    (
        "change",
        (
            "周澜说她挺难过的，我倒是很紧张。",
            "她和我的感觉分别是什么？",
            "说错了。我现在其实挺开心。",
            "跟刚才相比，谁的心情变了？",
            "只说说周澜的感受。",
        ),
    ),
)


def run(port, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    rows = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for name, qs in SCENES:
                sess = Session(browser, port, False, "deep", 404 if name == "relay" else 1320)
                try:
                    entries = []
                    for question in qs:
                        e = sess.say(question)
                        assert not (e.get("profile") or {}).get("enabled") and not (
                            e.get("journal") or {}
                        ).get("enabled")
                        assert all(1 <= i <= e["turn"] for i in e["sources"])
                        if e["text"]:
                            assert e["text"] in sess.page.inner_text("#log")
                        entries.append(
                            {
                                key: e.get(key)
                                for key in (
                                    "turn",
                                    "input",
                                    "text",
                                    "role",
                                    "sources",
                                    "signal",
                                    "style",
                                    "operation",
                                    "floor",
                                )
                            }
                        )
                    rows[name] = entries
                    sess.page.screenshot(path=str(ROOT / "adapters" / f"{tag}_{name}.png"))
                finally:
                    sess.close()
        finally:
            browser.close()
    out = ROOT / "results" / f"participant_conversation_{tag}.json"
    out.write_text(
        json.dumps(
            dict(
                scope="Independent browser sessions, synthetic inputs. Manual semantic review required.",
                scenes=rows,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print("Inspected rendering and references. Read text in", out.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
