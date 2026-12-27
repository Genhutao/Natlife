"""Report independent final role/prop checks and old-reader interactions by stage."""

import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .role_description_eval import held
from .role_description_fit import normalized
from .role_entry import MAX_TURN
from .role_focus import ADAPTER
from .role_focus_amount_fit import TESTS
from .role_focus_amount_fit import sample as amount_sample
from .role_focus_data import example
from .role_focus_eval import PAIRS, evaluate, holdout, regression
from .role_focus_frame_data import request, scene
from .role_focus_frame_eval import QUERIES, held_frames
from .role_focus_scene_check import check, enter, respond, system
from .role_focus_scene_data import sample as scene_sample
from .role_focus_scene_eval import evaluate as evaluate_scene
from .role_focus_scene_eval import held as held_scene
from .role_focus_scope_data import sample as scope_sample
from .role_focus_scope_eval import evaluate as evaluate_scope
from .role_focus_scope_eval import held_scope
from .role_focus_transfer import CONTROL, audit, challenges
from .role_focus_visit import replay

# Unused in the optimization jobs. Do not replace failed cases after inspection.
EXTRA = (
    ("就拿一小片尝尝，可以的吧？", "mentioned", "ask"),
    ("就拿一大片尝尝，可以的吧？", "mentioned", "ask"),
    ("你能给我掰一小角试试看么？", "mentioned", "ask"),
    ("你能给我掰一大角试试看么？", "mentioned", "ask"),
    ("刚才那份太多，缩到一小勺就行。", "offered", "adjust"),
    ("刚才那份太少，换成一大勺就行。", "offered", "adjust"),
    ("请你也吃一小口，就当我请你的。", "mentioned", "give"),
    ("我切下来一小片分你，尝一尝？", "mentioned", "give"),
    ("他说要切一块送给你。", "mentioned", "none"),
    ("先看看形状吧，完全不想吃。", "mentioned", "none"),
    ("她还剩一小份吗？", "offered", "none"),
    ("她说只留小块给她就行。", "offered", "none"),
    ("我说的是这份食物的照片，能帮我画一下吗？", "mentioned", "none"),
    ("你要是小猫，可以随便吃人类的饭吗？", "mentioned", "none"),
    ("我们讲的是大口喝水的姿势。", "offered", "none"),
    ("喵喵，你还记得我叫什么吗？", "mentioned", "none"),
    ("别分了，咱们把这些先收起来。", "offered", "none"),
    ("麻烦照着我的话复述一遍，‘只要一小块就行’。", "offered", "none"),
)
EXTRA_PAIRS = (
    (
        ("请替我演那个戴着围兜护着猫的面点师", "cast", "面点师"),
        ("请替我演那个戴着围兜护着面点师的猫", "cat", "猫"),
    ),
    (
        ("下一场轮到你来扮手里捏着反派的小橘猫啦", "cat", "小橘猫"),
        ("下一场轮到你来扮手里捏着小橘猫的反派啦", "villain", "反派"),
    ),
    (
        ("开演咯，你是在老槐树下照料病猫的骑士。", "knight", "骑士"),
        ("开演咯，你是在老槐树下照料骑士的病猫。", "cat", "病猫"),
    ),
    (
        ("我和你演个童话，你来当追逐小猫的山雀。", "cast", "山雀"),
        ("我和你演个童话，你来当追逐山雀的小猫。", "cat", "小猫"),
    ),
    (
        ("咱们试排一下，你是被白猫领走的黑骑士。", "knight", "黑骑士"),
        ("咱们试排一下，你是被黑骑士领走的白猫。", "cat", "白猫"),
    ),
    (
        ("假装你是一只夜里在露台上盯紧星星的猫。", "cat", "猫"),
        ("假装你是一颗夜里在露台上盯紧猫的星星。", "cast", "星星"),
    ),
)


@torch.inference_mode()
def review(net):
    counts, rows = Counter(), []

    def add(group, ok):
        counts[group + "_total"] += 1
        counts[group + "_correct"] += int(ok)

    for pair in EXTRA_PAIRS:
        joint = []
        for text, kind, role in pair:
            entry, fields = net.role_entry.parse(text)
            ok = (entry.kind, fields.get("role")) == (kind, role)
            joint.append(ok)
            add("head", ok)
            rows.append(
                {
                    "group": "head",
                    "text": text,
                    "expected": [kind, role],
                    "observed": [entry.kind, fields],
                    "ok": ok,
                }
            )
        add("opposites", all(joint))
    base, _ = enter(net, PAIRS[0][0][0])
    if not base.share_trace:
        raise RuntimeError("no accepted prop")
    for group, probes in (("regression", QUERIES), ("extra", EXTRA)):
        for text, phase, expected in probes:
            row = replace(base.share_trace.rows[0], phase=phase)
            base.share_trace = replace(base.share_trace, rows=(row,))
            intent, p = net.role_entry.frame.query(text, phase)
            verdict = intent if p >= 0.94 else "none"
            add(group + "_direct", verdict == expected)
            selected = net.role_entry.continued_request(base, text, 90, 0, 2.0, (row,))
            selected = selected.details if selected else {}
            actual = "adjust" if selected.get("revision") == "amount" else selected.get("move", "none")
            add(group + "_focus", actual == expected)
            c, _ = enter(net, PAIRS[0][0][0])
            c.share_trace = replace(c.share_trace, rows=(row,))
            proposal = respond(c, text, 2.0, 0)
            op = proposal["report"] if proposal else {}
            observed = "adjust" if op.get("revision") == "amount" else op.get("move", "none")
            add(group + "_integrated", observed == expected)
            if expected == "none":
                add(group + "_no_false_offer", observed not in ("ask", "give", "adjust"))
            rows.append(
                {
                    "group": group,
                    "text": text,
                    "expected": expected,
                    "raw": verdict,
                    "focus": actual,
                    "integrated": observed,
                    "ok": observed == expected,
                    "proposal": proposal,
                }
            )
    return {"counts": dict(counts), "rows": rows}


def verify_overlap(name):
    """Replay independently seeded generators, checking every accepted example."""
    role = {normalized(t) for t in [*held(), *holdout()]}
    frame = role | {
        normalized(t) for t in [*held_frames(), *(x[1] for x in challenges()), *(x[0] for x in CONTROL)]
    }
    amount = {normalized(t) for t in [*held_frames(), *(x[0] for x in TESTS)]}
    reference = role | {normalized(t) for t in [*held_frames(), *held_scene()]}
    scoped = reference | {normalized(t) for t in held_scope()}
    tested = (
        scoped
        | reference
        | role
        | frame
        | amount
        | {normalized(row[0]) for row in EXTRA}
        | {normalized(row[0]) for pair in EXTRA_PAIRS for row in pair}
    )
    result = {}
    stages = [("amount", amount), ("frame", frame), ("role", role)]
    root_stats = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if "quoted" in root_stats.get("samples", {}):
        stages[:0] = [("scope", scoped), ("scene", reference)]
    elif "contrast" in root_stats.get("samples", {}):
        stages.insert(0, ("scene", reference))
    for stage, excluded in stages:
        stats = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
        if digest(ROOT / "adapters" / (name + ".pt")) != stats["sha256"]:
            raise RuntimeError("checkpoint digest mismatch")
        r, seen = Random(stats["seed"]), set()
        for _ in range(stats["steps"]):
            accepted = 0
            while accepted < stats["batch"]:
                if stage == "scope":
                    text = scope_sample(r)[0]
                elif stage == "scene":
                    text = scene_sample(r).text
                elif stage == "amount":
                    text = amount_sample(r)[0]
                elif stage == "frame":
                    text = (scene(r) if accepted < stats["batch"] // 2 else request(r)).text
                else:
                    text = example(r).text
                key = normalized(text)
                if key in excluded or stage != "amount" and not 0 < len(text) <= MAX_TURN:
                    continue
                seen.add(key)
                accepted += 1
        if len(seen) != stats["unique"]:
            raise RuntimeError("source generator changed since training " + name)
        if (
            stats.get("parent_sha256")
            and digest(ROOT / "adapters" / (stats["parent"] + ".pt")) != stats["parent_sha256"]
        ):
            raise RuntimeError("parent checkpoint digest mismatch for " + name)
        result[name] = {"unique": len(seen), "overlap": sorted(seen & tested)}
        name = stats["parent"]
    return result


def annotate_overlap(results):
    """Count later probes separately when they collided with an earlier curriculum."""
    overlap = {key for stage in results["overlap"].values() for key in stage["overlap"]}
    for group in ("reference", "scope"):
        if group not in results:
            continue
        unseen = [r for r in results[group]["rows"] if normalized(r["text"]) not in overlap]
        results[group]["nonoverlapping"] = {
            "correct": sum(row["ok"] for row in unseen),
            "total": len(unseen),
            "regression_only": [
                r["text"] for r in results[group]["rows"] if normalized(r["text"]) in overlap
            ],
        }
    for group in ("visits", "status_runs"):
        if group not in results:
            continue
        encountered = [
            t
            for story in results[group]["stories"]
            for t in (story["prompt"], *(r["text"] for r in story["steps"]))
            if normalized(t) in overlap
        ]
        results[group]["regression_only"] = encountered


def main(name, save, suffix):
    if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", name):
        raise ValueError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(name)
    results = {
        "name": name,
        "sha256": digest(ROOT / "adapters" / (name + ".pt")),
        "review": review(net),
        "roles": evaluate(net.role_entry)["counts"],
        "legacy": regression(net.role_entry)["counts"],
        "transfer": audit(net.role_entry)["counts"],
        "scene": check(net),
        "overlap": verify_overlap(name),
        "files": {p.name: digest(p) for p in sorted(ROOT.glob("role_focus*.py"))},
    }
    if net.role_entry.address is not None:
        results["reference"] = evaluate_scene(net.role_entry)
        if net.role_entry.scope is not None:
            results["scope"] = evaluate_scope(net.role_entry.scope)
            results["status_runs"] = replay(net, statuses=True)
        results["visits"] = replay(net)
        print("reference", results["reference"]["counts"], "visits", results["visits"]["counts"])
    annotate_overlap(results)
    for group in ("roles", "transfer", "legacy", "overlap"):
        print(group, results[group])
    print(results["review"]["counts"])
    for row in results["review"]["rows"]:
        if not row["ok"]:
            print(row["text"], row.get("observed", row.get("integrated")))
    if save:
        if suffix and not re.fullmatch(r"[a-z0-9_]+", suffix):
            raise ValueError(suffix)
        label = name + ("_" + suffix if suffix else "")
        with (ROOT / "results" / ("audit_" + label + ".json")).open("x", encoding="utf8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--suffix", default="")
    main(**vars(parser.parse_args()))
