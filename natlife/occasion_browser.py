"""Exercise live web inference and stream cancellation on an isolated server."""

import argparse
import json
import time
from random import Random

from .concept_train import ROOT
from .reactivation_browser import Session, sync_playwright


def collisions(seed, meal, index, peer, venue):
    """Many recent records for each address, only one for their conjunction."""
    rng = Random(seed)
    people = rng.sample(
        ["小泉", "小钱", "阿茹", "言舟", "顾欣", "小彤", "晓晓", "苏玲", "陈远", "韦安", "林静", "许朗"],
        5,
    )
    places = rng.sample(
        [
            "九华山",
            "红叶路",
            "茶园",
            "新闻街",
            "莲花桥",
            "新城",
            "杨柳巷",
            "公园",
            "北海",
            "文艺街",
            "文化宫",
        ],
        5,
    )
    dishes = rng.sample(
        [
            "炒面",
            "白粥",
            "披萨",
            "面包",
            "冰粉",
            "牛肉面",
            "玉米",
            "红薯",
            "鸡蛋",
            "春卷",
            "凉皮",
            "河粉",
            "年糕",
            "煎饼",
            "糯米饭",
        ],
        10,
    )
    noise = [(a, venue) for a in people] + [(peer, p) for p in places]
    rng.shuffle(noise)
    items = [(a, p, f) for (a, p), f in zip(noise, dishes, strict=True)]
    items.insert(index, (peer, venue, meal))
    return [f"我跟{a}在{p}吃了{f}。" for a, p, f in items], f"和{peer}在{venue}那回，我吃的什么？"


def session(browser, port, case, src, seed, meal, peer, venue):
    events, question = collisions(seed, meal, src - 1, peer, venue)
    automatic = case != "sync"
    s = Session(
        browser, port, automatic, "auto" if case == "auto" else "deep", 432 if src == 1 else 1224
    )
    observed = []
    for prompt in events:
        turn = s.say(prompt)
        observed.append((turn.get("operation") or {}).get("event") == "record")
    n = len(s.events)
    start = time.monotonic()
    first = s.say(question)
    after = time.monotonic()
    if case == "topic":
        s.say("换个话题，三加五等于多少？")
    elif case == "quiet":
        s.say("请先别说话，让我自己静一会儿。")
    elif case == "pause":
        if any(e.get("continuous") for e in s.events if e["type"] == "ready"):
            assert s.page.locator("#intensity option[value=off]").is_disabled()
            case = "low"
            s.page.select_option("#intensity", "low")
            s.wait(lambda e: e["type"] == "attention" and e["attention"] == "low", n)
        else:
            s.page.select_option("#intensity", "off")
            s.wait(lambda e: e["type"] == "attention" and e["attention"] == "off", n)
    elif case == "stop":
        s.page.uncheck("#auto")
        s.wait(lambda e: e["type"] == "auto" and not e["auto"], n)
    elif case == "after":
        s.wait(lambda e: e["type"] == "awareness" and e["kind"] == "episode", n)
        s.say("换个话题，三加五等于多少？")

    def followup(e):
        return e["type"] == "step" and e.get("voluntary") and e.get("style") == "occasion"

    elapsed = None
    if case in ("deep", "auto", "low"):
        try:
            s.wait(followup, n, timeout=14)
            elapsed = round((time.monotonic() - start) * 1000, 1)
        except AssertionError:
            pass
    s.page.wait_for_timeout(2400 if case != "sync" else 520)
    accepted = [e for e in s.events[n:] if followup(e)]
    reviews = [e for e in s.events[n:] if e["type"] == "awareness" and e["kind"] == "episode"]
    errors = [e["type"] for e in s.events[n:] if e["type"] == "error" or e.get("kind") == "error"]
    correct = [e for e in accepted if meal in e["text"] and e["sources"] == [src]]
    info = first.get("operation") or {}
    same = info.get("event") == "budget" and not first["sources"] and meal not in first["text"]
    later = (
        len(correct) == len(accepted) == 1
        and correct[0]["operation"]["discovered"] > 1
        and len(set(correct[0]["operation"]["probes"][: correct[0]["operation"]["discovered"]])) > 1
    )
    panel = s.page.text_content("#mindLog")
    found_in_panel = bool("换线索回忆" in panel and "核对" in panel)
    if case == "sync":
        success = meal in first["text"] and first["sources"] == [src] and not accepted
    elif case in ("deep", "auto", "low"):
        success = same and later and found_in_panel
    else:
        success = same and not accepted
        if case == "after":
            success = success and any(e["details"]["confirmed"] for e in reviews)
    data = dict(
        case=case,
        seed=seed,
        meal=meal,
        expected=src,
        writes=sum(observed),
        total=len(events),
        first=first["text"],
        initial_sources=first["sources"],
        initial_operation=info,
        question=question,
        elapsed_first=round((after - start) * 1000, 1),
        elapsed_later=elapsed,
        reviews=[
            dict(summary=e["summary"], sources=e["sources"], details=e["details"]) for e in reviews
        ],
        sent=[dict(text=e["text"], sources=e["sources"], operation=e["operation"]) for e in accepted],
        errors=errors,
        panel=found_in_panel,
        success=bool(success and not errors),
    )
    data["profile_counts"] = first.get("occasions")
    if first.get("occasions"):
        data["success"] &= (
            first["occasions"]["recent"] == len(events) and first["occasions"]["patterns"] == 0
        )
    if case == "deep" and src == 1:
        s.page.locator("#mindHistory summary").click()
        s.page.wait_for_timeout(240)
        gap = s.page.locator("#log").evaluate("e=>e.scrollHeight-e.clientHeight-e.scrollTop")
        data["pixels_below_view"] = gap
        data["success"] &= gap < 4
        s.page.screenshot(path=str(ROOT / "adapters" / "occasion_review_frame.png"))
    s.close()
    print("result", case, src, data["success"], data["sent"], flush=True)
    return data


def run(port, tag, seed):
    path = ROOT / "results" / ("occasion_browser_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    runs = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for case, meal, src, peer, venue in (
                ("deep", "云吞", 1, "小梅", "春和路"),
                ("deep", "小笼包", 1, "小梅", "春和路"),
                ("auto", "油茶", 2, "陈诺", "海棠街"),
                ("sync", "鲜肉粽", 2, "陈诺", "海棠街"),
                ("topic", "葱油饼", 1, "苏雨", "清风桥"),
                ("quiet", "章鱼丸", 1, "苏雨", "清风桥"),
                ("pause", "桂花糕", 2, "小梅", "春和路"),
                ("stop", "南瓜饼", 1, "小梅", "春和路"),
                ("after", "烤鱼", 1, "小梅", "春和路"),
            ):
                runs.append(session(browser, port, case, src, seed + src, meal, peer, venue))
        finally:
            browser.close()
    with path.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                scope="Actual isolated Chromium chats, no profile, no journal, no artificial address mask. "
                "The first two histories differ only at the target food. Interrupted cases observe the 2.4 s window after intervention.",
                seed=seed,
                port=port,
                passed=sum(x["success"] for x in runs),
                total=len(runs),
                runs=runs,
            ),
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--seed", type=int, default=2593801)
    run(**vars(parser.parse_args()))
