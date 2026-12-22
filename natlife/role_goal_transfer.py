"""Fresh combinations for comparison after the first course audit.

Natural language turns here are neither imported by the course nor replayed for training.
Scores conditional on an annotated event isolate the transition from the language reader.
"""

import argparse
import json
from dataclasses import replace

import torch

from .concept_train import ROOT
from .continual import digest
from .role_goal_runtime import Cue, Motives

SCENES = (
    ("cat", "织梦人", "修好奶奶的唱片机", "花园门", "locked", "花园门锁了", "open", "other_gate"),
    ("knight", "老乐师", "替北境的居民报信", "塔底", "dark", "塔底漆黑一片", "illuminate", "wait_light"),
    ("villain", "水手长", "拿回那封旧信", "洛水", "water", "洛水没有船", "cross", "seek_bridge"),
    ("named", "小羽", "看看外婆是否安好", "钟楼", "lost", "找不到钟楼", "guide", "ask_path"),
    ("cat", "车夫", "让妹妹先回屋", "黄铜箱", "heavy", "黄铜箱一个人抬不起来", "lift", "use_cart"),
    ("knight", "银匠", "保住朋友的徽章", "布偶", "high", "布偶挂得太高了", "reach", "ladder"),
    ("villain", "工匠", "参加今晚的晚宴", "长裙", "torn", "长裙开线了", "mend", "sewing"),
    ("named", "见习生", "赶回山庄救急", "右膝", "injury", "右膝扭伤了", "tend", "rest"),
)
PEOPLE = {"cat": "小猫", "knight": "骑士", "villain": "反派", "named": "精灵"}
QUESTIONS = (
    ("我能怎样帮你一把呢？", "help", "specify"),
    ("能讲讲你这么做的理由吗？", "purpose", "explain"),
    ("很抱歉，我没法帮这个忙。", "deny", "adapt"),
    ("那再往后呢？", "next", "adapt"),
    ("算了，还是让我来帮你吧。", "grant", "accept"),
    ("接下来你准备做什么呀？", "next", "advance"),
)
NEGATIVE = (
    "你打算什么时候去吃饭？",
    "你看看我，像真的骑士吗？",
    "我说的是机会，不是开门。",
    "给我解释一下‘助人为乐’这个成语。",
    "如果我答应你，那你会不会高兴？",
    "你最喜欢吃的水果是哪一种？",
    "你能推荐首诗吗？",
    "我觉得刚才那个回答很奇怪。",
    "抱歉，我刚刚没听清你叫什么。",
    "我帮你？怎么突然说到这个话题上了？",
    "先别说话，轮到我了。",
    "我要上楼帮妈妈收衣服。",
    "放下之前的事，和我聊会儿天吧。",
    "先把‘然后呢’三个字重复一下。",
    "她宣布开门了，那是另一个故事。",
    "等我把规则念完再继续。",
)


def audit(brain, verbose):
    stats = {}

    def add(group, ok, text=None):
        counts = stats.setdefault(group, {"hits": 0, "total": 0})
        counts["hits"] += int(bool(ok))
        counts["total"] += 1
        if not ok and verbose and counts["total"] - counts["hits"] < 3:
            print(group, text)

    for i, (role, peer, goal, obj, obstacle, line, primary, alternate) in enumerate(SCENES):
        first = f"你演{PEOPLE[role]}，我扮演{peer}。"
        state, _ = brain.step(None, first, 1, 4, role)
        scene = f"你希望{goal}，可是{line}。你会怎么请求我帮忙呢？"
        state, reply = brain.step(state, scene, 2, 4, role)
        add(
            "surface_request",
            reply
            and all(x in reply.text for x in (peer, obj, goal))
            and reply.action == primary
            and reply.sources == (1, 2),
            scene,
        )
        original = state
        for turn, (question, _, expected) in enumerate(QUESTIONS, 3):
            state, reply = brain.step(state, question, turn, 4, role)
            ok = reply and goal in reply.text and peer in reply.text and reply.speech == expected
            if expected == "adapt":
                ok = ok and reply.action == alternate and obj in reply.text
            if expected in ("advance", "accept"):
                ok = ok and obj not in reply.text and reply.action == "none"
            add("surface_" + expected, ok, question)
            _, blank = brain.step(None, question, turn, 4, role)
            add("without_cues_silent", blank is None, question)
        for wrong in NEGATIVE:
            _, reply = brain.step(original, wrong, 3, 4, role)
            add("unrelated_silent", reply is None, wrong)
        # Supply identical event factors, then swap only one causal input.
        base, _ = brain.apply(None, ("cast", "none", "none", ("", "", peer), 1.0), 1, 4, role)
        state, reply = brain.apply(base, ("scene", obstacle, "uneasy", (goal, obj, ""), 1.0), 2, 4, role)
        add(
            "given_facts_request",
            reply and reply.action == primary and reply.pace == "urgent" and reply.sources == (1, 2),
            role,
        )
        alternate_goal = SCENES[(i + 1) % len(SCENES)][2]
        alternate_peer = SCENES[(i + 2) % len(SCENES)][1]
        for source, new, old, field in [
            (1, alternate_peer, peer, "peer"),
            (2, alternate_goal, goal, "goal"),
        ]:
            branch = replace(state, **{field: Cue.copy(new, source)})
            _, reply = brain.apply(branch, ("help", "none", "none", ("", "", ""), 1.0), 3, 4, role)
            add(
                "swap_" + field,
                reply
                and new in reply.text
                and old not in reply.text
                and reply.action == primary
                and reply.sources == (1, 2, 3),
                role,
            )
        for _, _, _, other_obj, other, _, other_action, _ in SCENES:
            if other == obstacle:
                continue
            branch = replace(state, obj=Cue.copy(other_obj, 2), obstacle=other)
            _, reply = brain.apply(branch, ("help", "none", "none", ("", "", ""), 1.0), 3, 4, role)
            add(
                "swap_obstacle",
                reply
                and other_obj in reply.text
                and obj not in reply.text
                and reply.action == other_action
                and peer in reply.text
                and goal in reply.text,
                role,
            )
        for affect, tempo in (("anger", "urgent"), ("steady", "deliberate"), ("hope", "normal")):
            branch, initial = brain.apply(
                state, ("emotion", "none", affect, ("", "", ""), 1.0), 3, 4, role
            )
            _, follow = brain.apply(branch, ("help", "none", "none", ("", "", ""), 1.0), 4, 4, role)
            add(
                "affect_carry",
                initial
                and follow
                and follow.pace == tempo
                and follow.state.mood == affect
                and follow.sources == (1, 2, 3, 4),
                role,
            )
        for turn, (_, intent, expected) in enumerate(QUESTIONS, 3):
            state, reply = brain.apply(state, (intent, "none", "none", ("", "", ""), 1.0), turn, 4, role)
            add(
                "given_facts_sequence",
                reply
                and reply.speech == expected
                and goal in reply.text
                and peer in reply.text
                and (expected != "adapt" or reply.action == alternate),
                role,
            )
    return stats


def run(names, policy, save, verbose):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    result = {
        "policy": policy,
        "audit": digest(ROOT / "role_goal_transfer.py"),
        "runtime": digest(ROOT / "role_goal_runtime.py"),
        "weights": {k: digest(ROOT / "adapters" / (k + ".pt")) for k in [*names, policy]},
        "results": {},
    }
    for name in names:
        result["results"][name] = audit(Motives.load(name, policy), verbose)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if save:
        if not save.replace("_", "").isalnum():
            raise ValueError("invalid output")
        with (ROOT / "results" / ("role_goal_" + save + ".json")).open("x", encoding="utf8") as handle:
            handle.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--names",
        nargs="+",
        default=["n1_role_goal", "n1_role_goal_general_draft", "n1_role_goal_general"],
    )
    p.add_argument("--policy", default="n1_role_goal_policy")
    p.add_argument("--save", default="")
    p.add_argument("--verbose", action="store_true")
    run(**vars(p.parse_args()))
