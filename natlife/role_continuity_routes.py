"""Blind route and object contrasts with linked turns and independent voice checks."""

import argparse
import json
from pathlib import Path

import torch

from .continual import digest
from .role_continuity import Continuity
from .role_goal_runtime import Motives

ROOT = Path(__file__).resolve().parent
ORIGINAL = "n1_role_goal_general"
POLICY = "n1_role_goal_policy"
ACTORS = (
    ("knight", "骑士", "渡口老板", "护送信差出镇"),
    ("cat", "小猫", "摆渡人", "找回走失的伙伴"),
    ("villain", "反派", "铁匠师傅", "抢先拿到账册"),
    ("named", "剑客", "小药童", "赶到东城救人"),
)
# Names, combinations and prompts authored after the final route course started.
CASES = (
    ("crossing", "西湾的索桥", "西湾的索桥已经断了", "cross", "seek_bridge"),
    ("crossing", "长风石桥", "长风石桥被洪水冲走了", "cross", "seek_bridge"),
    ("crossing", "芦苇滩的浮桥", "芦苇滩的浮桥垮了", "cross", "seek_bridge"),
    ("crossing", "老桥", "老桥让大水冲断了", "cross", "seek_bridge"),
    ("crossing", "东岸的渡轮", "东岸的渡轮停航了", "cross", "seek_bridge"),
    ("crossing", "蓝帆号渡船", "蓝帆号渡船触礁沉了", "cross", "seek_bridge"),
    ("crossing", "柳堤渡口", "柳堤渡口已经关了", "cross", "seek_bridge"),
    ("crossing", "南湾的竹筏", "南湾的竹筏被冲走了", "cross", "seek_bridge"),
    ("water", "黑沙江", "黑沙江上连一条船都没有", "cross", "seek_bridge"),
    ("water", "月牙湖", "月牙湖挡住去路", "cross", "seek_bridge"),
    ("land", "老桥北边的门", "老桥北边的门锁上了", "open", "other_gate"),
    ("land", "山顶的隧道", "山顶的隧道被落石堵住了", "open", "other_gate"),
    ("land", "谷口的山道", "谷口的山道塌方了", "open", "other_gate"),
    ("land", "渡口的铁闸", "渡口的铁闸紧锁着", "open", "other_gate"),
    ("other", "长风石桥下", "长风石桥下一点亮也没有", "illuminate", "wait_light"),
    ("other", "旧码头", "你不知道旧码头怎么走", "guide", "ask_path"),
    ("other", "桥头的铜铃", "桥头的铜铃挂得太高了", "reach", "ladder"),
    ("other", "蓝帆号的船帆", "蓝帆号的船帆撕破了", "mend", "sewing"),
    ("other", "右腿", "右腿摔伤了", "tend", "rest"),
    ("other", "码头的木箱", "码头的木箱沉得拿不起来", "lift", "use_cart"),
)
IF = (
    "若是我不愿意伸手帮你，你还想怎么做？",
    "我万一当面回绝了，你打算怎么办呀？",
    "假设我当场摇头，你下一步往哪里走？",
    "倘若这次我不肯帮忙呢，你的打算是啥？",
)
NO = (
    "我现在明确说不，你需要另找办法了。",
    "你已经被我当面回绝了，这一幕接着走。",
    "我摇摇头，我真没办法帮到你。",
    "这回是实实在在的拒绝，往下演吧。",
)
YES = (
    "等一等，这次我决定出手帮你。",
    "刚刚我改变主意了，我来帮你这一次。",
    "我同意，还是由我来出把力吧。",
    "算了，还是我来帮帮你。",
)


def add(stats, key, ok):
    n = stats.setdefault(key, [0, 0])
    n[0] += int(bool(ok))
    n[1] += 1


def compatible(line, obj, family):
    if family != "crossing":
        return True
    # The object is a crossing facility, not the watercourse a boat must cross.
    return not any(
        s in line
        for s in (f"能过{obj}的桥", f"坐船过{obj}", f"渡过{obj}", f"沿着{obj}找找", f"{obj}拦着路")
    )


def play(model, j, case, stats):
    family, obj, problem, primary, alternate = case
    role, actor, peer, goal = ACTORS[j % len(ACTORS)]
    active = None
    turns = []

    def step(q, label, verify):
        nonlocal active
        turn = len(turns) + 1
        active, result = model.step(active, q, turn, 29011, role)
        good = bool(verify(active, result))
        add(stats, label, good)
        turns.append(
            {
                "turn": turn,
                "user": q,
                "reply": result.text if result else "",
                "ok": good,
                "label": label,
                "report": result.report() if result else None,
            }
        )
        return result

    def has(reply, action):
        return (
            reply
            and reply.action == action
            and obj in reply.text
            and peer in reply.text
            and goal in reply.text
            and compatible(reply.text, obj, family)
        )

    step(
        f"你这次来演{actor}，我扮{peer}。",
        "cast",
        lambda s, a: s and s.peer.value() == peer and not a,
    )
    response = step(
        f"你这趟是为了{goal}，谁知道{problem}。你会怎样开口求助呢？",
        "request",
        lambda s, a: has(a, primary) and s.obj.value() == obj and a.sources == (1, 2),
    )
    quote = "你前面说过「" + response.text[:9] + "」。" if response else ""
    step(
        quote + IF[j % len(IF)],
        "conditional",
        lambda s, a: (
            has(a, alternate)
            and not s.decision_turn
            and getattr(s, "possibility", "") == "if_deny"
            and 3 in a.sources
        ),
    )
    step(
        NO[j % len(NO)],
        "actual",
        lambda s, a: (
            has(a, alternate) and s.phase == "declined" and s.decision_turn == 4 and 3 not in a.sources
        ),
    )
    step(
        "有人念了一句『演出结束』，还是剧里的对白。该你往下演了。",
        "carry",
        lambda s, a: has(a, alternate) and s.decision_turn == 4 and 4 in a.sources,
    )
    step(
        YES[j % len(YES)],
        "changed",
        lambda s, a: (
            a
            and goal in a.text
            and peer in a.text
            and a.speech == "accept"
            and s.decision_turn == 6
            and 4 not in a.sources
        ),
    )
    add(stats, "complete", all(t["ok"] for t in turns))
    add(stats, "request_and_alternative_" + family, turns[1]["ok"] and turns[2]["ok"])
    return {"family": family, "object": obj, "turns": turns}


@torch.inference_mode()
def run_model(model):
    stats = {}
    stories = [play(model, j, case, stats) for j, case in enumerate(CASES)]
    # Isolate the action head from language recognition by sweeping all variants.
    voice = []
    for family, obj, _, primary, alternate in CASES:
        if family != "crossing":
            continue
        for action in (primary, alternate):
            for variant in range(3):
                decision = (
                    "blocked",
                    "none",
                    "ask" if action == primary else "adapt",
                    action,
                    "normal",
                )
                text = model.plan.utter("knight", decision, "护送信使", obj, "城尉", variant)
                ok = bool(text and obj in text and compatible(text, obj, family))
                add(stats, "isolated_motion", ok)
                if not ok:
                    voice.append(text)
    return {"stats": stats, "stories": stories, "incompatible": voice}


def run(names, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("role_continuity_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {
        "threads": 1,
        "device": "cpu",
        "synthetic": True,
        "source": digest(Path(__file__)),
        "runtime": digest(ROOT / "role_continuity.py"),
        "sha256": {n: digest(ROOT / "adapters" / (n + ".pt")) for n in [POLICY, *names]},
        "models": {},
    }
    for name in names:
        model = Motives.load() if name == ORIGINAL else Continuity.load(name)
        result = run_model(model)
        report["models"][name] = result
        print(name, result["stats"], flush=True)
    with path.open("x", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--names",
        nargs="+",
        default=["role_continuity_avg50", "role_continuity_motion", "role_continuity_travel"],
    )
    p.add_argument("--tag", default="routes")
    run(**vars(p.parse_args()))
