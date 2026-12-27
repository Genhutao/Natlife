"""Exercise the actual scene reader, share memory and voice on isolated conversations."""

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict

import torch

from .concept_train import ROOT
from .continual import digest
from .role_focus import ADAPTER
from .role_focus_scene_check import enter, respond, system
from .role_focus_scene_eval import STORIES, evaluate
from .role_focus_scope_eval import RUNS

EXPECTED = (
    (("ask", "一小口早餐"), ("ask", "小块早餐"), ("requested", "早餐"), ("role", "猫")),
    (("ask", "一大口煎饼"), ("ask", "小块煎饼"), ("requested", "煎饼"), ("role", "小猫")),
    (("object", "灯笼"), ("role", "小猫")),
    (
        ("contrast", "她"),
        ("recipient", "她"),
        ("decliner", "你"),
        ("contrast", "你"),
        ("recipient", "你"),
        ("decliner", "她"),
    ),
)


STATUS = (
    (("ask", "吃"), ("object", "灯笼")),
    (("decline", "布丁"), ("history", "布丁")),
    (("ask", "一大口煎饼"), ("ask", "小块煎饼"), ("history", "煎饼")),
)


def replay(net, *, statuses=False):
    counts, stories = Counter(), []
    prompts, targets = (RUNS, STATUS) if statuses else (STORIES, EXPECTED)
    for (prompt, turns), desired in zip(prompts, targets, strict=True):
        role = net.role_entry.parse(prompt)[0].kind
        c, _ = enter(net, prompt, role)
        initial = getattr(c, "scene_focus", None)
        story = {"prompt": prompt, "frame": asdict(initial) if initial else None, "steps": []}
        for turn, (text, (move, slot)) in enumerate(zip(turns, desired, strict=True), 2):
            response = respond(c, text, float(turn), (turn - 1) % 3)
            right = bool(response and response["report"]["move"] == move and slot in response["line"])
            if statuses and right and move in ("history", "decline"):
                expected = "stop" if move == "decline" else "withdrawn" if slot == "布丁" else "prepared"
                right = response["report"]["angle"] == expected and not response["report"]["performed"]
            if not response:
                c.turn += 1
            counts["turns"] += 1
            counts["ok"] += int(right)
            story["steps"].append(
                {"text": text, "expect": [move, slot], "ok": right, "response": response}
            )
        story["ok"] = all(row["ok"] for row in story["steps"])
        counts["stories"] += 1
        counts["complete"] += int(story["ok"])
        stories.append(story)
    return {"counts": dict(counts), "stories": stories}


def run(name, save):
    if not re.fullmatch(ADAPTER + r"(?:_[a-z0-9]+)*", name):
        raise ValueError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    net = system(name)
    result = replay(net)
    print(result["counts"])
    for group in result["stories"]:
        print(group["prompt"], group["frame"])
        for step in group["steps"]:
            reply = step["response"]
            print(step["text"], step["ok"], (reply["line"], reply["sources"]) if reply else None)
    result.update(
        name=name,
        sha256=digest(ROOT / "adapters" / (name + ".pt")),
        probes=evaluate(net.role_entry),
    )
    if net.role_entry.scope is not None:
        result["status_runs"] = replay(net, statuses=True)
        print("status", result["status_runs"]["counts"])
    if save:
        with (ROOT / "results" / ("visit_" + name + ".json")).open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--save", action="store_true")
    run(**vars(p.parse_args()))
