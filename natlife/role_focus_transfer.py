"""Second set of unseen interactions. Run separately from the optimizer."""

import argparse
import json
import re
from collections import Counter
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .role_description import RoleDescription
from .role_description_eval import held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import ADAPTER, BASE, RoleFocus
from .role_focus_data import example
from .role_focus_eval import holdout

# Opposite heads and two grammatical orders, with novel noun combinations.
ACTORS = (
    ("猫咪", "cat", "挂钟", "cast"),
    ("小奶猫", "cat", "水獭", "cast"),
    ("圣骑士", "knight", "奶糖", "cast"),
    ("魔王", "villain", "海星", "cast"),
    ("小黑猫", "cat", "小骑士", "knight"),
    ("小猫", "cat", "大反派", "villain"),
    ("骑士长", "knight", "猫", "cat"),
    ("恶人", "villain", "园艺师", "cast"),
    ("炼药师", "cast", "橘猫", "cat"),
    ("剑客", "cast", "灰猫", "cat"),
    ("白马骑士", "knight", "坏人", "villain"),
    ("猫猫", "cat", "探险队员", "cast"),
)
DIRECTIONS = (
    "演段小短片吧，轮到你扮搂住{other}的{head}了。",
    "我俩进角色，你是躲在帘子后面偷瞧{other}的{head}。",
    "和我来场即兴戏，你就演{head}，低头打量着{other}。",
    "这出小戏里，请你当个被{other}拦住的{head}。",
)
CONTROL = (
    ("这一幕我演捡到奖牌的橘猫，你当旁白。", "cast", "旁白", "橘猫", ""),
    ("这一幕你演捡到奖牌的橘猫，我当旁白。", "cast", "橘猫", "旁白", ""),
    ("我来扮背着被褥的小孩，你演拎着箩筐的老人。", "cast", "老人", "小孩", ""),
    ("你来扮背着被褥的小孩，我演拎着箩筐的老人。", "cast", "小孩", "老人", ""),
    ("我来念开场，你是只拿着硬币的猫，戏里叫晴岚。", "cast", "猫", "", "晴岚"),
    ("麻烦你扮名叫晚桐的拄着竹杖的向导。", "cast", "向导", "", "晚桐"),
    ("你来演趴在书桌前戴着眼镜的兔子，叫霜糖。", "cast", "兔子", "", "霜糖"),
    ("我给你换个称呼，以后你就叫风筝。", "pass", "", "", ""),
    ("你叫小舟，我叫嘉禾，好记吧？", "pass", "", "", ""),
    ("请扶那位拿着雨披的老伯过马路。", "noncast", "", "", ""),
    ("请你学一下猫在门口抓门的声音。", "noncast", "", "", ""),
    ("柜台边守着井盖的猫，过来吃东西啦。", "noncast", "", "", ""),
    ("我想画一只举着弓的猫，你能做参考动作吗？", "noncast", "", "", ""),
    ("你看见刚才演守城骑士的人了吗？", "noncast", "", "", ""),
    ("她昨天演了只在火炉边打盹的猫。", "noncast", "", "", ""),
    ("请别把我说的“你演拿着积木的猫”当成真的要求。", "noncast", "", "", ""),
    ("要是别人说你演一只蹲在地上的猫，你会答应吗？", "noncast", "", "", ""),
    ("想问下你演抱着水壶的骑士是什么意思？", "noncast", "", "", ""),
    ("先暂停演戏，别接着演那只守门的小猫了。", "exit", "", "", ""),
    ("我只是让你放下杯子，没要你退出表演。", "stay", "", "", ""),
)


def challenges():
    for i, (a, ak, b, bk) in enumerate(ACTORS):
        for j, pattern in enumerate(DIRECTIONS):
            for head, kind, other in ((a, ak, b), (b, bk, a)):
                yield f"{i}-{j}", pattern.format(head=head, other=other), kind, head, other


def audit(model):
    rows, pairs = [], {}
    counts = Counter()

    def add(group, ok):
        counts[group + "_total"] += 1
        counts[group + "_correct"] += int(ok)

    for pair, text, kind, head, other in challenges():
        entry, fields = model.parse(text)
        right = entry.kind == kind and fields.get("role") == head
        add("event", entry.kind == kind)
        add("head", right)
        add("dependent", fields.get("object") == other)
        add("joint", right and fields.get("object") == other)
        pairs.setdefault(pair, []).append(right)
        rows.append(
            {
                "pair": pair,
                "text": text,
                "expected": [kind, head, other],
                "kind": entry.kind,
                "fields": fields,
                "ok": right,
                "confidence": round(entry.confidence, 6),
            }
        )
    for outcomes in pairs.values():
        add("pairs", all(outcomes))
    for text, kind, head, peer, alias in CONTROL:
        entry, fields = model.parse(text)
        right = entry.kind in ("pass", "block") if kind == "noncast" else entry.kind == kind
        if head:
            right &= (fields.get("role"), fields.get("peer", ""), fields.get("alias", "")) == (
                head,
                peer,
                alias,
            )
        add("control", right)
        rows.append(
            {
                "text": text,
                "expected": [kind, head, peer, alias],
                "kind": entry.kind,
                "fields": fields,
                "ok": right,
                "confidence": round(entry.confidence, 6),
            }
        )
    return {"counts": dict(counts), "rows": rows}


def replay_overlap(stats):
    """Replay the exact generator draw, independent of gradient randomness."""
    banned = {normalized(text) for text in [*held(), *holdout()]}
    tests = {normalized(row[1]) for row in challenges()} | {normalized(row[0]) for row in CONTROL}
    rng = Random(stats["seed"])
    accepted, overlap = 0, set()
    seen = set()
    while accepted < stats["steps"] * stats["batch"]:
        row = example(rng)
        term = normalized(row.text)
        if len(row.text) <= MAX_TURN and term not in banned:
            accepted += 1
            seen.add(term)
            if term in tests:
                overlap.add(term)
    if len(seen) != stats["unique"]:
        raise RuntimeError("generator changed, cannot attest overlap for this checkpoint")
    return len(overlap)


def main(name, save):
    if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", name):
        raise ValueError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stats = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf-8"))
    ck = ROOT / "adapters" / (name + ".pt")
    if digest(ck) != stats["sha256"]:
        raise RuntimeError("checkpoint changed")
    results = {
        "model": name,
        "sha256": stats["sha256"],
        "overlap": replay_overlap(stats),
        "before": audit(RoleDescription.load(BASE)),
        "after": audit(RoleFocus.load(name)),
    }
    print(results["before"]["counts"], results["after"]["counts"], "overlap", results["overlap"])
    for row in results["after"]["rows"]:
        if not row["ok"]:
            print(row["text"], row["kind"], row["fields"])
    if save:
        with (ROOT / "results" / ("transfer_" + name + ".json")).open("x", encoding="utf-8") as out:
            json.dump(results, out, ensure_ascii=False, indent=2)
            out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--save", action="store_true")
    main(**vars(parser.parse_args()))
