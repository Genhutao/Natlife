"""Closed-loop browser checks, holding named participants, focus and prior answers apart."""

import argparse
import json
from pathlib import Path

from .word_gesture_browser import ROOT, Session, digest, sync_playwright


def conversations():
    def op(text, move, turn, *, angle=None, refs=None, **props):
        return text, dict(
            intent="adjustment", move=move, angle=angle or move, refs=refs or [turn], **props
        )

    return dict(
        reverse=[
            ("你是谁？", dict(contains="Galaxy")),
            op("你说话好慢", "lag", 2, participant="agent", observed="low", aim="up", evidence="慢"),
            op("我想让你快一点", "faster", 3, aim="up"),
            op(
                "刚才我是嫌你太快还是太慢？", "what_speed", 4, angle="faster", refs=[3, 4], contains="快"
            ),
            op("我说反了", "invert", 5, angle="slower", refs=[3, 4, 5], aim="down", contains="慢"),
            op("刚才我希望你快点还是慢点", "what_speed", 6, angle="slower", refs=[5, 6], contains="慢"),
        ],
        yield_floor=[
            op("你讲话太快啦", "rush", 1, aim="down", observed="high"),
            op("慢一点我跟不上", "slower", 2, aim="down"),
            ("我还没说完", dict(quiet=True)),
            ("我说完了，换你了", dict(quiet=False, unrelated=True)),
            op("以后简短一点", "shorter", 5, aim="down"),
            ("你会一直记住我说的话吗", dict(unrelated=True, pref="compact", origin_pref=5)),
        ],
        compliment=[
            op("你回得可真够快的，我等到花都谢了", "lag", 1, aim="up"),
            op("怎么这么慢呀", "why_lag", 2, attitude="reason", evidence="慢"),
            op("你回得好快啊", "quick", 3, aim="none"),
            op("我是夸你呢", "positive", 4, refs=[3, 4], contains="谢"),
            op("你也说快点", "faster", 5, aim="up"),
        ],
        attribution=[
            op("人家嫌我回消息太慢呜呜", "own_slow", 1, participant="peer"),
            op("那刚才慢的人是谁？", "what_speed", 2, participant="peer", angle="own_slow", refs=[1, 2]),
            op("我想让你快一点", "faster", 3),
            ("复述：你说话好慢", dict(exact="你说话好慢", unrelated=True)),
            op("刚才我是嫌你太快还是太慢？", "what_speed", 5, angle="faster", refs=[3, 5]),
            op("我说我闺蜜回得太快", "other_fast", 6, participant="other"),
            op(
                "刚才到底谁语速快", "what_speed", 7, angle="other_fast", refs=[6, 7], participant="other"
            ),
        ],
        change_topic=[
            op("我说话好慢", "own_slow", 1, participant="peer"),
            op("没事，你慢慢说", "patient", 2, aim="none"),
            op("我是说我语速慢，不是你", "own_slow", 3, participant="peer"),
            op("小敏说话贼慢", "other_slow", 4, participant="other"),
            ("你爱自己吗", dict(unrelated=True, angle="self_regard")),
            ("你也喵！", dict(contains="喵", unrelated=True)),
            ("你喵喵叫给我听", dict(contains="喵", unrelated=True)),
        ],
        correction=[
            op("你回消息也忒磨叽了", "lag", 1),
            op("你怎么还说要慢一点儿呢", "lag", 2),
            op("不是说你，我说我自己打字太慢", "own_slow", 3, participant="peer"),
            op("那刚才慢的人是谁？", "what_speed", 4, participant="peer", angle="own_slow", refs=[3, 4]),
            op("我说话很快", "own_fast", 5, aim="none"),
        ],
        presentation=[
            op("你说话太啰嗦了", "long", 1),
            ("你是怎么学习的", dict(pref="compact", origin_pref=1, unrelated=True)),
            op("详细一点讲吧", "fuller", 3),
            ("你是怎么学习的", dict(pref="expanded", origin_pref=3, unrelated=True)),
            op(
                "刚才我希望你详细点还是简短点",
                "what_size",
                5,
                angle="fuller",
                refs=[3, 5],
                contains="详细",
            ),
        ],
        parallel=[
            op("你说话好慢", "lag", 1),
            op("你说话太啰嗦了", "long", 2),
            op("刚才我是嫌你太快还是太慢？", "what_speed", 3, angle="lag", refs=[1, 3], contains="慢"),
            op("刚才我希望你详细点还是简短点", "what_size", 4, angle="long", refs=[2, 4]),
            ("你说的没错", dict(unrelated=True)),
            ("你爱自己吗", dict(unrelated=True, angle="self_regard")),
        ],
        cat=[
            ("请扮演一只小猫", dict(role="cat")),
            op("你说话好慢", "lag", 2, refs=[1, 2], role_condition="cat"),
            ("我来抱抱你", dict(intent="gesture", initiator="user")),
            ("别演了", dict(role="none")),
            op("刚才我是嫌你太快还是太慢？", "what_speed", 5, angle="other", origin=0),
        ],
    )


def inspect(session, case):
    rows = []
    for text, checks in case:
        result = session.say(text)
        op = result.get("operation") or {}
        presentation = result.get("presentation") or op.get("presentation") or {}
        explanation = result.get("deliberation") or {}
        summary = explanation.get("summary", "")
        line = result["text"]
        quiet = not result["outgoing"] and not line
        fields = dict(**op)
        fields.update(
            role=result["role"],
            unrelated=op.get("intent") != "adjustment",
            refs=result["sources"],
            exact=line,
            quiet=quiet,
            pref=presentation.get("aim"),
            origin_pref=presentation.get("source"),
        )
        errors = [
            k
            for k, v in checks.items()
            if (
                v not in line
                if k == "contains"
                else v not in summary
                if k == "evidence"
                else fields.get(k) != v
            )
        ]
        if not checks.get("quiet") and (not line or not result["ended"]):
            errors.append("missing")
        if op.get("intent") == "adjustment" and (
            not summary or "未能完整复核" in summary or "elapsed_ms" not in explanation
        ):
            errors.append("summary")
        if not session.page.locator("#mindLine").is_visible() or session.errors:
            errors.append("ui")
        if errors:
            print("FAIL", text, errors, op, result["sources"], flush=True)
        rows.append(
            dict(
                question=text,
                reply=line,
                summary=summary,
                operation=op,
                presentation=presentation,
                sources=result["sources"],
                role=result["role"],
                expected=checks,
                passed=not errors,
                errors=errors,
            )
        )
    return rows


def run(port, tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = ROOT / "results" / ("word_adjustment_browser_" + tag + ".json")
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
                    if name in ("reverse", "attribution"):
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
        "word_adjustment.py",
        "word_adjustment_session.py",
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
        weights=digest(ROOT / "adapters" / "n1_word_adjustment_roles_context.pt"),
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
