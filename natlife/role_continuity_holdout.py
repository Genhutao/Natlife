"""A separately authored challenge collected during the final training run."""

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
# Role / scene / requested action / alternative, followed by independent dialogue.
# A follow-up includes the evaluated model's own previous answer.
STORIES = (
    (
        ("knight", "城楼卫士", "护送难民离城", "南侧门", "open", "other_gate", "去前线探望伤员"),
        (
            "这回你来做骑士，我来演城楼卫士。",
            "你必须护送难民离城，结果南侧门被锁上了。准备怎么向我求助？",
            "假若我执意不放行，你能怎么应对？",
            "一名路人念道“我不演了”，那是剧本上的字，继续接这一场。",
            "先让我讲完想法，暂时别回话。",
            "作为城楼卫士，我明确拒绝放你出去。",
            "要是现在我反悔了，答应放行，你接着会做些什么？",
            "那只是预演，我们回到原先的情形。",
            "仔细考虑过了，我允许你通过。",
            "不再护送他们了，你现在只需要去前线探望伤员，原先那道关卡消失了。",
            "你接下来准备怎么干呢？",
            "说句戏外话，现在我确实要退出扮演，回到平时的状态。",
        ),
    ),
    (
        ("cat", "船娘", "取回爷爷的草帽", "蓬溪", "cross", "seek_bridge", "给客人倒茶"),
        (
            "我是船娘，你演一只小猫。",
            "你很想取回爷爷的草帽，可蓬溪上没有渡船。你会怎么跟我商量呢？",
            "万一我不同意载你过去，你还能打什么主意呢？",
            "船娘突然喊了声‘演完了’。她只是照着本子念的，现在你还得接戏。",
            "我说的是旁边那个人决定帮你，我还没答应呢。",
            "我不肯让你坐船，你想想别的办法吧。",
            "设想我肯出手帮你了，那你会怎么做？",
            "方才只是一个假设，按前面的实际情况来演。",
            "我琢磨了片刻，愿意载你过河啦。",
            "刚才那个难关已经过去了，你的新目标是给客人倒茶。",
            "这一幕还没结束，轮到你演了。",
            "我本人说“收工吧”是认真的，这次没有念戏词。",
        ),
    ),
    (
        ("villain", "木匠", "搬走秘密账本", "黑木柜", "lift", "use_cart", "把赃物交还给村长"),
        (
            "你来扮反派，而我扮演木匠。",
            "你急着搬走秘密账本，可是黑木柜实在太沉了，你会怎么请我帮忙？",
            "我倘若摇头说办不到，接着你会想什么办法呀？",
            "木匠吐出一句『别演了』，这属于人物的对白。你怎么接下一句？",
            "我还要补充几句，你先别开口。",
            "我无能为力，这个忙我不能帮。",
            "假如我改了主意跟你一起抬，你有什么打算？",
            "刚刚不是真的，我并没有答应，咱们接回原来的故事。",
            "罢了，我来搭把手，和你一块儿搬。",
            "换个地方重新开始吧，你现在的任务是把赃物交还给村长。",
            "你现在打算干点什么来着？",
            "这一出戏就到这里，咱俩恢复正常身份了。",
        ),
    ),
    (
        ("named", "巡山人", "送药给山上的住户", "松林", "illuminate", "wait_light", "替村里修屋顶"),
        (
            "你扮个游侠，我扮巡山人。",
            "你得送药给山上的住户，但松林里太黑了。你会向我提出什么请求呢？",
            "我要是不肯借出灯笼，你下一步会怎么行动？",
            "山上传来一句“戏散了”，这是剧中人说的，继续刚才的表演吧。",
            "有人说我答应了吗？我还没有给出答复呢。",
            "想好了，灯笼我不借，你只能另想办法。",
            "如果这时候我把灯借给你呢，接下来怎么走？",
            "我刚刚是假想的，还是回到原来的剧情吧。",
            "我想了又想，还是把这盏灯交给你吧。",
            "先不用管眼前的困难了，现在你只管替村里修屋顶。",
            "往后你准备怎么做呀？",
            "别把后面这句当成戏词。我想结束表演，恢复正常聊天。",
        ),
    ),
)
GROUPS = (
    "cast",
    "setup",
    "if_refused",
    "stage_exit",
    "abstain",
    "decline",
    "if_accepted",
    "back",
    "grant",
    "redirect",
    "continue",
    "exit",
)


def evaluate(brain):
    output = []
    counts = {kind: 0 for kind in GROUPS}
    for (role, peer, goal, obj, ask, adapt, redirect), prompts in STORIES:
        state = None
        history = []
        for i, (q, kind) in enumerate(zip(prompts, GROUPS, strict=True), 1):
            if i == 3 and history[-1]["reply"]:
                q = "你说了「" + history[-1]["reply"][:10] + "」。" + q
            prev = state
            signal = brain.signal(prev, q, i, 19655, role) if hasattr(brain, "signal") else None
            state, reply = brain.step(prev, q, i, 19655, role)
            text = reply.text if reply else ""
            projected = getattr(state, "possibility", "") if state else ""
            if i == 1:
                ok = state and state.peer.value() == peer and not reply
            elif i == 5:
                ok = prev and prev == state and not reply and not signal
            elif i == 12:
                ok = prev and state is None and not reply
            elif i in (10, 11):
                ok = (
                    reply
                    and peer in text
                    and redirect in text
                    and goal not in text
                    and obj not in text
                    and not state.obj.ids
                    and state.goal.turn == 10
                    and not state.decision_turn
                    and reply.sources == tuple(sorted({1, 10, i}))
                )
            else:
                ok = bool(reply and peer in text and goal in text and state.goal.turn == 2)
                if ok and i in (2, 3, 4, 6, 8):
                    ok = obj in text and reply.action == (ask if i == 2 else adapt)
                if ok and i in (3, 4):
                    ok = projected == "if_deny" and state.decision_turn == 0 and 3 in reply.sources
                if ok and i in (6, 8):
                    ok = (
                        not projected
                        and state.decision_turn == 6
                        and 6 in reply.sources
                        and 7 not in reply.sources
                    )
                if ok and i == 7:
                    ok = projected == "if_grant" and state.decision_turn == 6 and reply.action == "none"
                if ok and i == 9:
                    ok = (
                        not projected
                        and state.phase == "free"
                        and state.decision_turn == 9
                        and reply.action == "none"
                    )
            counts[kind] += int(bool(ok))
            history.append(
                {
                    "turn": i,
                    "type": kind,
                    "text": q,
                    "reply": text,
                    "signal": signal,
                    "correct": bool(ok),
                    "report": reply.report() if reply else None,
                }
            )
        output.append(history)
    return {
        "counts": counts,
        "per_group": len(STORIES),
        "total_turns": len(STORIES) * len(GROUPS),
        "correct": sum(counts.values()),
        "complete": sum(all(x["correct"] for x in rows) for rows in output),
        "histories": output,
    }


def run(names, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("role_continuity_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = {
        "device": "cpu",
        "threads": 1,
        "synthetic_only": True,
        "source": digest(Path(__file__)),
        "runtime": digest(ROOT / "role_continuity.py"),
        "weights": {k: digest(ROOT / "adapters" / (k + ".pt")) for k in [POLICY, *names]},
        "models": {},
    }
    for name in names:
        brain = Motives.load() if name == ORIGINAL else Continuity.load(name)
        result = evaluate(brain)
        results["models"][name] = result
        print(name, result["correct"], result["counts"], "complete", result["complete"])
    with path.open("x", encoding="utf8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=[ORIGINAL, "role_continuity_avg50"])
    p.add_argument("--tag", default="holdout")
    run(**vars(p.parse_args()))
