"""Cross-day recall with confusable people, duplicate anchors, corrections and unrelated turns."""

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_holdout import CHAINS, HOLDOUT
from .link_readout import load_association
from .timeline import batch_text
from .trace_memory import Timeline, load_timeline

DAY = date(2028, 2, 28)
CASES = [
    ("那回去海洋馆的时候，中午吃的啥？", "冰粉", [1, 2]),
    ("我和程雨去海洋馆那天晚餐是什么？", "豆腐脑", [1, 3]),
    ("吃冰粉那天我去了哪里？", None, []),
    ("中午吃冰粉那天去过哪儿？", "海洋馆", [2, 1]),
    ("还记得我乘缆车那次看了哪本书？", "白夜行", [4, 5]),
    ("当时看《白夜行》那天，我晚上点的什么？", "豆腐脑", [5, 3]),
    ("我去美术馆的那天午餐是什么？", None, []),
    ("我跟程语去海洋馆的那一天，中午吃的什么？", None, []),
    ("去图书馆那个时候，我早饭吃了什么？", None, []),
    ("我跟顾青一块去图书馆那天，早上吃的啥？", "桂花糕", [6, 7]),
    ("去过海洋馆那天，早饭我吃了什么？", None, []),
]
EPISODES = [
    (0, "我今天跟程雨一起去了海洋馆。"),
    (0, "今天中午我和程雨一起吃了冰粉。"),
    (0, "我今天晚餐吃了豆腐脑。"),
    (0, "今天我坐缆车出门。"),
    (0, "今天我读了《白夜行》。"),
    (5, "我和顾青一起去了图书馆。"),
    (5, "我早上吃了桂花糕。"),
    (12, "我跟顾清去了图书馆。"),
    (12, "我今天早饭吃了番薯。"),
]


def day(i):
    return DAY + timedelta(days=i)


def join(assoc, session, q, now, pending=None):
    x = assoc.parse(q)
    request = assoc.query(x, pending, now, 1)
    out = assoc.recall(session, request, now)
    return dict(
        query=q,
        kind=int(x.kind.argmax()),
        target=int(x.target.argmax()),
        anchor=int(x.key.argmax()),
        **out,
    )


@torch.inference_mode()
def run(match="n1_link_read", encoder_name="n1_link"):
    version = encoder_name if match == "n1_link_read" else encoder_name + "_faded"
    torch.set_num_threads(2)
    calendar = load_timeline()
    assoc = load_association(calendar, match=match, encoder_name=encoder_name)
    report = dict(
        weights={
            name: digest(ROOT / "adapters" / (name + ".pt"))
            for name in (
                "n1_contrast",
                "n1_cue",
                *(
                    ("n1_focused_link", "n1_calendar_route")
                    if encoder_name == "n1_bond"
                    else (encoder_name,)
                ),
                match,
            )
        },
        cases=[],
        groups={},
    )

    def check(group, row, want, refs):
        ok = want == row["token"] and refs == row["sources"]
        counts = report["groups"].setdefault(group, dict(n=0, ok=0, wrong=0, abstained=0))
        counts["n"] += 1
        counts["ok"] += int(ok)
        counts["wrong"] += int(not ok and bool(row["token"]))
        counts["abstained"] += int(row["token"] is None)
        if group == "manual" or group == "followup" or not ok and counts["n"] - counts["ok"] <= 3:
            report["cases"].append(dict(group=group, expected=want, refs=refs, result=row, ok=ok))
            print(group, row["query"], want, row["token"], row["sources"], ok, flush=True)

    session = Timeline(calendar)
    for i, text in EPISODES:
        session.record(text, day(i))
    for q, want, refs in CASES:
        check("manual", join(assoc, session, q, day(24)), want, refs)
    for question, clue, want, refs in [
        ("24天前中午我吃的是什么？", "那天我跟程雨一起的。", "冰粉", [2]),
        ("24天前中午我吃的是什么？", "那天我跟程语一起的。", None, []),
        ("24天前我晚餐吃了啥？", "给你个提示，我去了海洋馆。", "豆腐脑", [1, 3]),
        ("24天前中午我吃的是什么？", "我说的是去图书馆的那天。", None, []),
    ]:
        obs = calendar.event(question)
        pending = assoc.pending(obs, day(24), len(EPISODES) + 1)
        r = join(assoc, session, clue, day(24), pending)
        r["prior_question"] = question
        r["unaided"] = session.recall(question, day(24))["token"]
        check("followup", r, want, refs)
    # A stream with issues near the 32-day boundary. Ten observations on most days,
    # including same-day corrections and a strongly conflicting meal.
    rng = random.Random(2135)
    session = Timeline(calendar)
    entries = []
    ambiguous = Counter()
    for i in range(384):
        site = "".join(rng.choices("红秋木银丁香岸船星岛南沙香新枫北舟莲烟湖花山桥", k=3)) + "园"
        meal = "".join(rng.choices("柚奶芽西青梅糯石湖茶豆酸桂云兰盐姜粥藕蜜椒瓜白", k=3)) + "糕"
        person = (
            rng.choice("顾符涂简戴肖万")
            + rng.choice("月秋江雨明松欣竹岚馨妍")
            + rng.choice("越影穿历田雨文风诺和")
        )
        statements = [
            "我早上吃了煎饺。",
            "午餐我吃了海鲜面。",
            "我在练琴。",
            "我今天觉得特别开心。",
            "晚饭我吃了年糕。",
            "我坐电车上班。",
            "我读了《故都的秋》。",
            "今天我去了银行。",
            f"今天我和{person}一起去了{site}。",
            f"我中午跟{person}一起吃了{meal}。",
        ]
        for text in statements:
            session.record(text, day(i))
        entries.append((site, meal, person))
        if i % 32 != 31:
            continue
        for j in range(i - 31, i + 1):
            place, food, name = entries[j]
            refs = [10 * j + 9, 10 * j + 10]
            for index, field_label in enumerate(("place", "meal")):
                if sum(entry[index] == entries[j][index] for entry in entries[-32:]) > 1:
                    ambiguous[field_label] += 1
            check("join", join(assoc, session, f"我去{place}那天午饭吃的什么？", day(i)), food, refs)
            check(
                "with_name",
                join(assoc, session, f"和{name}一起去{place}那次，中午吃了什么？", day(i)),
                food,
                refs,
            )
            check(
                "reverse",
                join(assoc, session, f"午饭吃{food}那天，去了哪里？", day(i)),
                place,
                refs[::-1],
            )
            check(
                "wrong_peer",
                join(assoc, session, f"和{name[:-1]}宇一起去{place}那次，中午吃了什么？", day(i)),
                None,
                [],
            )
            check(
                "wrong_place",
                join(assoc, session, f"我去{place[:-1]}城那天午饭吃的什么？", day(i)),
                None,
                [],
            )
            check("expired", join(assoc, session, f"去{place}那天中午吃的啥？", day(i + 32)), None, [])
        print("days", i + 1, flush=True)
    report["writes"] = session.state.count
    report["non_unique_queries_in_original_denominator"] = ambiguous
    neutral = [q for seq in HOLDOUT.values() for q in seq] + [q for chain in CHAINS for q, k in chain]
    pred = assoc.encoder(*batch_text(neutral))[0].kind.argmax(1)
    report["unrelated"] = dict(
        n=len(neutral),
        selected=int((pred > 0).sum()),
        linked=int((pred == 1).sum()),
        other_calendar=int(((pred == 4) | (pred == 5)).sum()),
        named=int((pred == 6).sum()),
        social=int((pred == 7).sum()),
    )
    print(report["groups"], report["unrelated"], flush=True)
    (ROOT / "results" / (version + "_audit.json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", choices=["n1_link_read", "n1_link_match"], default="n1_link_read")
    parser.add_argument(
        "--encoder-name",
        choices=[
            "n1_link",
            "n1_bridge",
            "n1_calendar_route",
            "n1_social_link",
            "n1_focused_link",
            "n1_bond",
        ],
        default="n1_link",
    )
    run(**vars(parser.parse_args()))
