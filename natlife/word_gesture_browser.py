"""Role perspective, evidence and deactivation in an actual browser."""

import argparse
import json
from pathlib import Path

from .word_exchange_browser import ROOT, Session, digest, sync_playwright


def conversations():
    role = ("请扮演一只小猫", dict(role="cat"))

    def act(t, k, w, move="act", refs=None):
        return t, dict(
            contact=k,
            initiator=w,
            move=move,
            scene_only=True,
            performed=False,
            intent="gesture",
            refs=refs or [1, 2],
        )

    def ask(t, k, w, origin, n):
        return t, dict(
            contact=k,
            initiator=w,
            move="recall",
            origin=origin,
            refs=[1, origin, n] if origin else [1, n],
        )

    return dict(
        switch=[
            role,
            act("你摸摸我", "touch", "actor"),
            ask("刚才是谁摸谁呀", "touch", "actor", 2, 3),
            act("这次换我了", "touch", "user", "reverse", [1, 2, 3, 4]),
            ask("是你摸我还是我摸你", "touch", "user", 4, 5),
            act("反过来吧", "touch", "actor", "reverse", [1, 2, 4, 5, 6]),
            ("不要再摸我", dict(move="stop", refs=[1, 6, 7])),
            ask("谁摸的谁来着", "touch", "actor", 6, 8),
            ("轮到你了", dict(no_scene=True)),
            ("别演了", dict(role="none")),
        ],
        mirror=[
            role,
            act("我摸摸你", "touch", "user"),
            ask("刚才是谁摸谁呀", "touch", "user", 2, 3),
            act("换你了", "touch", "actor", "reverse", [1, 2, 3, 4]),
            ask("刚才谁摸了谁的头", "touch", "actor", 4, 5),
            act("那我来吧", "touch", "user", "reverse", [1, 2, 4, 5, 6]),
            ("不演啦", dict(role="none")),
            ("刚才谁摸谁啊", dict(no_scene=True)),
        ],
        memory=[
            role,
            ("复述：你摸摸我", dict(exact="你摸摸我", no_scene=True)),
            ask("谁摸了谁呀", "touch", "none", 0, 3),
            act("小猫不哭，我来安慰你", "comfort", "user", refs=[1, 4]),
            act("你也安慰安慰我好不好", "comfort", "actor", refs=[1, 5]),
            act("现在咱俩换一下", "comfort", "user", "reverse", [1, 5, 6]),
            ask("刚才谁在安慰谁", "comfort", "user", 6, 7),
        ],
        compliment=[
            role,
            act("我来夸夸你", "praise", "user"),
            ask("刚才是你夸我吗", "praise", "user", 2, 3),
            act("换你夸夸我", "praise", "actor", refs=[1, 4]),
            ask("刚才谁夸谁", "praise", "actor", 4, 5),
            act("这次反过来", "praise", "user", "reverse", [1, 4, 5, 6]),
        ],
        distinct=[
            role,
            act("来玩逗猫棒", "toy", "user"),
            act("你抱抱我吧", "hug", "actor", refs=[1, 3]),
            act("我摸摸你的脑袋", "touch", "user", refs=[1, 4]),
            ask("刚才是谁抱谁", "hug", "actor", 3, 5),
            ask("谁摸了谁呀", "touch", "user", 4, 6),
            ("换个话题", dict(no_scene=True)),
            ("那换你呢", dict(no_scene=True)),
        ],
        pause=[
            role,
            act("我抱住你", "hug", "user"),
            act("该你了", "hug", "actor", "reverse", [1, 2, 3]),
            ("我没让你抱我", dict(move="stop")),
            ("我不需要你停下来", dict(no_scene=True)),
            ("复述：你抱抱我", dict(exact="你抱抱我", no_scene=True)),
            ("退出角色", dict(role="none")),
            role,
            (
                "刚才谁在抱谁",
                dict(contact="hug", initiator="none", move="recall", origin=0, refs=[8, 9]),
            ),
        ],
    )


def inspect(session, case):
    rows = []
    for t, expected in case:
        r = session.say(t)
        op = r.get("operation") or {}
        fields = dict(
            op,
            role=r["role"],
            style=r["style"],
            refs=r["sources"],
            exact=r["text"],
            no_scene=op.get("intent") != "gesture",
        )
        ok = all(fields.get(k) == v for k, v in expected.items())
        if op.get("intent") == "gesture":
            ok = (
                ok
                and bool((r.get("deliberation") or {}).get("summary"))
                and bool(op.get("affect_state")) == (op["move"] in ("act", "same", "reverse"))
            )
        ok = ok and bool(r["text"]) and session.page.locator("#mindLine").is_visible()
        if not ok:
            print("FAIL", t, expected, fields, flush=True)
        rows.append(
            dict(
                question=t,
                reply=r["text"],
                sources=r["sources"],
                expected=expected,
                operation=op,
                passed=ok,
            )
        )
    return rows


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("word_gesture_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    cases = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for i, (name, case) in enumerate(conversations().items()):
                s = Session(browser, port, False, "auto", 426 if i % 2 else 1180)
                try:
                    cases[name] = inspect(s, case)
                    # A step event arrives before the browser has finished scrolling.
                    s.page.wait_for_function(
                        """() => {
                        const log = document.querySelector('#log');
                        const last = log.querySelector('article.bubble:last-of-type');
                        return last && log.scrollHeight - log.clientHeight - log.scrollTop < 2 &&
                               last.getBoundingClientRect().bottom <= log.getBoundingClientRect().bottom + 1;
                        }""",
                        timeout=3500,
                    )
                    if name in ("mirror", "switch", "distinct"):
                        s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + name + ".png")))
                finally:
                    s.close()
        finally:
            browser.close()
    flags = [v["passed"] for rows in cases.values() for v in rows]
    sources = {
        k: digest(ROOT / k)
        for k in (
            Path(__file__).name,
            "word_exchange_session.py",
            "word_gesture_session.py",
            "word_gesture.py",
            "initiative_runtime.py",
            "dialogue_web.py",
            "word_acting.py",
            "word_use_session.py",
            "joint_session.py",
        )
    }
    data = dict(
        scope="Scripted role exchanges, semantic attribution, pause and recall, including development phrases. No claim of generalization.",
        scenes=cases,
        passed=sum(flags),
        total=len(flags),
        sources=sources,
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(sum(flags), len(flags))
    if not all(flags):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tag", required=True)
    run(**vars(parser.parse_args()))
