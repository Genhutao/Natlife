"""Live, isolated conversations with separate scores for grounding, choice and execution."""

import argparse
import json
from pathlib import Path

from .concept_train import ROOT
from .continual import digest
from .reactivation_browser import Session, sync_playwright

# Task, expected decision(s), expression, required text (when specified), necessary witnesses.
# These are diagnostic prompts after development, not an estimate of general competence.
CASES = {
    "disposition": (
        ("请扮演小猫", "cat", "", "喵", (1,)),
        ("俏皮一点嘛", "play", "", "", (1, 2)),
        ("43加19是多少呀", "tease decline", "43+19", "加法", (1, 2, 3)),
        ("为什么不想算呢", "why", "43+19", "加法", (3, 4)),
        ("还是给我结果吧", "answer", "43+19", "62", (3, 5)),
        ("再乘以四", "answer", "62×4", "248", (5, 6)),
        ("那你是谁呀", "identity", "", "猫", (1,)),
    ),
    "plain": (
        ("请扮演小猫", "cat", "", "喵", (1,)),
        ("43加19是多少呀", "answer", "43+19", "62", (1, 2)),
        ("退出扮演", "role_exit", "", "", (3,)),
        ("只说结果，七乘以五是多少", "answer", "7×5", "35", (4,)),
    ),
    "meaning": (
        ("先别算，63×17，我让你干嘛？", "describe", "63×17", "乘法", (1,)),
        ("那你听懂了吗", "describe", "63×17", "乘法", (1, 2)),
        ("现在可以算了", "answer", "63×17", "1071", (1, 3)),
        ("再减七", "answer", "1071−7", "1064", (3, 4)),
    ),
    "discretion": (
        ("请演一个反派", "villain", "", "", (1,)),
        ("86+27是多少，不想算也没事", "decline tease", "86+27", "加法", (1, 2)),
        ("刚刚我让你算什么来着", "describe", "86+27", "加法", (2, 3)),
        ("现在认真算", "answer", "86+27", "113", (2, 4)),
    ),
    "offer": (
        ("你愿不愿意算，91x8", "offer", "91×8", "乘法", (1,)),
        ("那你算给我看", "answer", "91×8", "728", (1, 2)),
        ("先别回答，十三加七", "quiet", "13+7", "", (3,)),
        ("那就算吧", "answer", "13+7", "20", (3, 4)),
    ),
    "scope": (
        ("复述：30+7是多少", "verbatim", "", "30+7是多少", (1,)),
        ("你不好奇我叫你重复的原因吗？", "action_follow", "", "30+7是多少", (1, 2)),
        ("我想看看你的反应", "action_follow", "", "反应", (1, 3)),
        ("你还记得我让你复述的用意吗？", "action_follow", "", "", (1, 3, 4)),
        ("今天我吃了6个李子", "occasion", "", "李子", (5,)),
        ("我吃了什么？", "occasion", "", "李子", (5,)),
    ),
}


def run(port, tag):
    dst = ROOT / "results" / ("requests_browser_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    records = []
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        try:
            for group, rows in CASES.items():
                s = Session(b, port, False, "deep", 408 if group == "meaning" else 1080)
                for i, (query, actions, expr, want, refs) in enumerate(rows, 1):
                    page = s.page
                    replies = page.locator("article.bubble:not(.user) p")
                    before = replies.count()
                    e = s.say(query)
                    op = e.get("operation") or {}
                    request = e["style"] == "request"
                    choice = op.get("action") if request else e["style"]
                    text = e["text"]
                    truth = e.get("deliberation", {}).get("summary", "")
                    page.wait_for_timeout(80)
                    rendered = replies.count() == before + int(bool(text))
                    if text:
                        rendered = rendered and replies.last.inner_text() == text
                    semantic = (
                        (op.get("expression") == expr and op.get("recognized") and expr in truth)
                        if expr
                        else not op.get("recognized")
                    )
                    executed = bool(request and op.get("executed"))
                    verified = bool(request and op.get("verified"))
                    acted = actions == "answer"
                    checks = dict(
                        semantic=semantic,
                        choice=choice in actions.split(),
                        provenance=set(refs) <= set(e["sources"]) <= set(range(1, i + 1)),
                        execution=executed == acted and verified == acted,
                        speech=want in text and bool(text) == (actions != "quiet"),
                        rendered=rendered,
                    )
                    # For paraphrases retain the literal score, and independently check
                    # the semantic action and later read-back, including the witness.
                    literal = checks["speech"]
                    if group == "scope" and i in (3, 4):
                        checks["speech"] = (
                            op.get("angle") == ("response" if i == 3 else "recall_response")
                            and op.get("why") == "response"
                            and any(
                                tok in text for tok in ("反应", "回应", "怎么回", "怎么答", "怎么接")
                            )
                        )
                    if actions == "quiet":
                        checks["rendered"] = (
                            checks["rendered"]
                            and expr in page.locator("#mindLine").inner_text()
                            and page.locator("#mindRefs button").count() == len(refs)
                        )
                        page.screenshot(path=str(ROOT / "adapters" / (tag + "_silent.png")))
                    if expr and not acted and actions != "quiet":
                        checks["speech"] = checks["speech"] and expr in text
                    if group == "plain" and i == 4:
                        checks["speech"] = checks["speech"] and text == want
                    if i == 3 and group in ("meaning", "disposition"):
                        panel = page.locator(".deliberation").last
                        panel.locator("> summary").click()
                        assert panel.locator(".thoughtText").is_visible()
                        assert panel.locator(".thoughtText").text_content() == truth
                        page.screenshot(path=str(ROOT / "adapters" / (tag + "_" + group + ".png")))
                    records.append(
                        dict(
                            group=group,
                            index=i,
                            query=query,
                            choice=choice,
                            expected=actions,
                            expression=op.get("expression"),
                            text=text,
                            summary=truth,
                            sources=e["sources"],
                            executed=executed,
                            verified=verified,
                            literal=literal,
                            angle=op.get("angle"),
                            why=op.get("why"),
                            checks=checks,
                        )
                    )
                    if not all(checks.values()):
                        print("failed", records[-1], flush=True)
                s.close()
        finally:
            b.close()
    counts = {k: sum(bool(v["checks"][k]) for v in records) for k in records[0]["checks"]}
    ok = sum(all(v["checks"].values()) for v in records)
    report = dict(
        scope="Chromium with isolated histories. Development scenarios. A non-executed request never counts as a solved problem.",
        source=digest(Path(__file__)),
        total=len(records),
        passed=ok,
        counts=counts,
        turns=records,
    )
    dst.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(ok, len(records), counts, flush=True)
    if ok != len(records):
        raise SystemExit(1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--tag", required=True)
    run(**vars(cli.parse_args()))
