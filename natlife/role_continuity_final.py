"""Final scene review. Earlier route and scene cases are now development data."""

import argparse
import json
from pathlib import Path

import torch

from .continual import digest
from .role_continuity import Continuity
from .role_continuity_audit import legacy, metrics
from .role_continuity_holdout import evaluate
from .role_continuity_routes import run_model
from .role_goal_runtime import Motives

ROOT = Path(__file__).resolve().parent
FRESH = (
    (
        "knight",
        "骑士",
        "夜渡船工",
        "去城里领取物资",
        "龙泉桥",
        "龙泉桥塌了",
        "cross",
        "seek_bridge",
        "这次我若是当面回绝了你，你准备另想什么主意？",
        "这次你确实被我亲口拒绝了，往后接戏。",
        "我刚刚说反了，这一次我愿意帮你。",
    ),
    (
        "cat",
        "小猫",
        "采茶人",
        "赶回村里送点心",
        "石滩的小舟",
        "石滩的小舟进水了",
        "cross",
        "seek_bridge",
        "假如我不肯送你到对面，那你打算如何应付？",
        "你的提议被我拒绝了，接着往下说吧。",
        "之前那话我收回，我来载你过去好了。",
    ),
    (
        "villain",
        "反派",
        "守城官",
        "抢先拿到情报",
        "西城闸口",
        "西城闸口紧闭",
        "open",
        "other_gate",
        "要是你被我拒之门外，你会有别的主意吗？",
        "我已经决定拒绝给你开闸。",
        "我想法变了，现在允许你过去。",
    ),
    (
        "named",
        "武士",
        "武馆教头",
        "找回祖父的旧剑",
        "长廊",
        "长廊黑得什么也看不清",
        "illuminate",
        "wait_light",
        "如果这一次我不答应你呢，接下来你会怎么办？",
        "我告诉你，我不想把灯借给你。",
        "前面我弄错了，我这就把灯交给你。",
    ),
)


def fresh(model):
    histories = []
    for role, actor, peer, goal, obj, body, primary, alternate, branch, refusal, grant in FRESH:
        turns = []
        state = None
        prompts = [
            f"你来演个{actor}，我来当{peer}。",
            f"你想{goal}，但{body}。你怎么请我帮忙呢？",
            branch,
            "邻居嚷道：“戏演完了！”这是他在剧中的话。你接着说下一句吧。",
            refusal,
            grant,
            "演出正式结束，现在请恢复普通身份。",
        ]
        for i, q in enumerate(prompts, 1):
            if i == 3 and turns[-1]["answer"]:
                q = "听你方才讲“" + turns[-1]["answer"][:9] + "”。" + q
            before = state
            state, answer = model.step(state, q, i, 23411, role)
            text = answer.text if answer else ""
            if i == 1:
                good = state and state.peer.value() == peer and not answer
            elif i == 7:
                good = before and not state and not answer
            else:
                good = answer and goal in text and peer in text
                if i < 6:
                    good = good and obj in text and answer.action == (primary if i == 2 else alternate)
                if i in (3, 4):
                    good = (
                        good
                        and not state.decision_turn
                        and getattr(state, "possibility", "") == "if_deny"
                        and 3 in answer.sources
                    )
                if i == 5:
                    good = (
                        good
                        and state.phase == "declined"
                        and state.decision_turn == 5
                        and 3 not in answer.sources
                    )
                if i == 6:
                    good = (
                        good
                        and state.phase == "free"
                        and state.decision_turn == 6
                        and 5 not in answer.sources
                    )
            turns.append(
                {
                    "turn": i,
                    "input": q,
                    "answer": text,
                    "ok": bool(good),
                    "operation": answer.report() if answer else None,
                }
            )
        histories.append(turns)
    return {
        "total": sum(len(h) for h in histories),
        "passed": sum(x["ok"] for h in histories for x in h),
        "complete": sum(all(x["ok"] for x in h) for h in histories),
        "histories": histories,
    }


def run(name):
    if not name.startswith("role_continuity_") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    out = ROOT / "results" / (name + "_final.json")
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    brain = Continuity.load(name)
    stats = {
        "device": "cpu",
        "threads": 1,
        "synthetic_only": True,
        "name": name,
        "weights": {
            k: digest(ROOT / "adapters" / (k + ".pt"))
            for k in (name, "n1_role_goal_general", "n1_role_goal_policy")
        },
        "sources": {
            k: digest(ROOT / (k + ".py"))
            for k in (
                "role_continuity_final",
                "role_continuity",
                "role_continuity_model",
                "role_continuity_audit",
                "role_continuity_holdout",
                "role_continuity_routes",
            )
        },
        "fresh_original": fresh(Motives.load()),
        "fresh": fresh(brain),
        "development": metrics(brain),
        "legacy": legacy(brain),
        "previous_holdout": evaluate(brain),
        "routes": run_model(brain),
    }
    print(
        "new", stats["fresh_original"]["passed"], stats["fresh"]["passed"], stats["fresh"]["complete"]
    )
    print("development", stats["development"]["stats"])
    print("legacy", stats["legacy"])
    print("previous", stats["previous_holdout"]["correct"], stats["previous_holdout"]["complete"])
    print("routes", stats["routes"]["stats"])
    for rows in stats["fresh"]["histories"]:
        for x in rows:
            if not x["ok"]:
                print("MISS", x["input"], x["answer"])
    with out.open("x", encoding="utf8") as stream:
        json.dump(stats, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="role_continuity_revisions")
    run(**vars(p.parse_args()))
