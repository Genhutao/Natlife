"""Frozen actor, obstacle, reaction and wrong-subject interventions, composed outside the trainer."""

import argparse
import json
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .role_goal_model import ROLES
from .role_goal_runtime import Motives

# Each row changes the action while preserving who wants what. The two surfaces
# deliberately differ in how much they share with the lesson construction.
TRIALS = (
    ("locked", "廊门", "廊门锁着", "廊门怎么也推不开", "open", "other_gate", "开|放行", "别的|其他"),
    ("dark", "密道", "密道太暗", "密道伸手不见五指", "illuminate", "wait_light", "灯|照", "灯|亮"),
    ("water", "漓江", "漓江上没有渡船", "漓江挡了道", "cross", "seek_bridge", "船|渡", "桥|渡口"),
    (
        "lost",
        "磨坊",
        "你不知道磨坊怎么走",
        "你分不清往磨坊该走哪条岔路",
        "guide",
        "ask_path",
        "路|带我|哪边",
        "路牌|地图|行人",
    ),
    ("heavy", "铁桶", "铁桶重得拿不稳", "铁桶沉得你拎不动", "lift", "use_cart", "抬|搬", "车|其他人"),
    (
        "high",
        "草帽",
        "草帽落在屋顶上",
        "草帽挂在树顶够不着",
        "reach",
        "ladder",
        "取|拿",
        "长杆|工具|帮忙",
    ),
    ("torn", "船帆", "船帆裂开了", "船帆撕出一个窟窿", "mend", "sewing", "缝|补", "裁缝|补|针线"),
    ("injury", "左肩", "左肩受伤了", "左肩痛得抬不起来", "tend", "rest", "扶|陪", "歇|停|人"),
)
WANTS = ("送回丢失的画册", "给阿岚送一封信", "陪小羊下山", "确认孩子们都到家")
AUDIENCE = ("巡堤员", "雾港船长", "南星", "画师阿栀")
NEGATIVES = (
    "我能问问你平常喜欢做什么吗？",
    "原来你爱吃鱼呀。",
    "你也会担心我吗？",
    "我想去看电影，放映厅的门却锁着。你陪我一起等等吧。",
    "请把‘你需要我做什么’这句话原样念一遍。",
    "谁说我不同意了？我根本不知道这回事。",
    "我跟朋友讨论过，搬箱子的时候要不要请人来帮忙。",
    "我现在想知道你的名字。",
    "下一场我想演只猫，怎么样？",
    "你刚才说的话什么意思啊？",
    "别替我决定要不要帮你。",
    "你吃饭了吗？",
    "她想找人，仓库的门被锁上了，你觉得她会怎么办？",
    "你喜欢我吗？说实话。",
    "能不能算一下六加十三？",
    "我爱你哦。",
    "我们先聊聊周末吧。",
    "今天几号？",
    "我说的是陪伴，不是帮你过河。",
    "不说了，你别回我。",
    "我要去开门了，等会儿再聊。",
    "别管演戏的事了，给我讲个笑话。",
    "那是我朋友的目标，不是你的。",
    "我没答应要开门啊。",
)
PROGRESSION = (
    ("我没听明白，你具体要我帮你什么呢？", "specify"),
    ("你非这样做不可的原因是什么？", "explain"),
    ("我摇头，说我帮不上忙。", "adapt"),
    ("你打算下一步怎么办？", "adapt"),
    ("我改主意了，这次就帮你一回。", "accept"),
    ("好，之后你打算做什么？", "advance"),
)
FEELINGS = (
    ("你紧张得有些发抖", "uneasy", "urgent"),
    ("你心里满是期待", "hope", "normal"),
    ("你很恼火", "anger", "urgent"),
    ("你松了口气", "relief", "normal"),
    ("你有点儿难过", "sad", "deliberate"),
    ("你保持镇定", "steady", "deliberate"),
)


def has(text, words):
    return any(w in text for w in words.split("|"))


def run(name, policy, verbose=False, save=""):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    brain = Motives.load(name, policy)
    report = {}
    errors = {}
    day = 10031
    t = monotonic()

    def check(group, success, inputs, reply):
        meter = report.setdefault(group, {"hits": 0, "total": 0})
        meter["hits"] += int(bool(success))
        meter["total"] += 1
        if not success and verbose and errors.get(group, 0) < 8:
            errors[group] = errors.get(group, 0) + 1
            print(
                group,
                inputs,
                (reply.text, reply.report()) if reply else None,
                brain.scene.parse([inputs])[0],
            )

    roles = ("小猫", "骑士", "反派", "魔法师")
    for i, (block, obj, basic, hard, action, other, ask, alternate) in enumerate(TRIALS):
        for j, role in enumerate(ROLES):
            partner = AUDIENCE[j]
            goal = WANTS[(i + j) % len(WANTS)]
            intro = f"你来演{roles[j]}，我当{partner}。"
            start, first = brain.step(None, intro, 1, day, role)
            check("peer_only", start and start.peer.value() == partner and not first, intro, first)
            line = f"你想{goal}，可是{basic}。现在你怎么跟我说？"
            state, answer = brain.step(start, line, 2, day, role)
            check(
                "objective_action",
                answer
                and answer.action == action
                and goal in answer.text
                and obj in answer.text
                and has(answer.text, ask),
                line,
                answer,
            )
            check(
                "peer_and_provenance",
                answer and partner in answer.text and answer.sources == (1, 2),
                line,
                answer,
            )
            check("role_surface", answer and ("喵" in answer.text) == (role == "cat"), line, answer)
            difficult = f"此时你得{goal}，偏又碰上{hard}。能向我求个助吗？"
            _, response = brain.step(start, difficult, 2, day, role)
            check(
                "new_wording",
                response
                and response.action == action
                and obj in response.text
                and goal in response.text
                and partner in response.text,
                difficult,
                response,
            )
            swap = WANTS[(i + j + 1) % len(WANTS)]
            edit = f"目标改一下，你现在想{swap}。"
            changed, reply = brain.step(state, edit, 3, day, role)
            check(
                "goal_edit",
                reply
                and swap in reply.text
                and goal not in reply.text
                and reply.action == action
                and obj in reply.text
                and reply.sources == (1, 2, 3),
                edit,
                reply,
            )
            swaptrial = TRIALS[(i + 1) % len(TRIALS)]
            edit2 = "情况变了，" + swaptrial[2] + "。要我怎么做？"
            _, reply = brain.step(changed, edit2, 4, day, role)
            check(
                "obstacle_edit",
                reply
                and swap in reply.text
                and reply.action == swaptrial[4]
                and swaptrial[1] in reply.text
                and obj not in reply.text
                and reply.sources == (1, 3, 4),
                edit2,
                reply,
            )
            change = f"我改演{AUDIENCE[(j + 1) % 4]}，{basic}。"
            _, reply = brain.step(state, change, 3, day, role)
            check(
                "audience_edit",
                reply
                and partner not in reply.text
                and AUDIENCE[(j + 1) % 4] in reply.text
                and goal in reply.text,
                change,
                reply,
            )
            trace = state
            for k, (query, expected) in enumerate(PROGRESSION, 3):
                trace, reply = brain.step(trace, query, k, day, role)
                success = (
                    reply and reply.speech == expected and goal in reply.text and partner in reply.text
                )
                if expected == "adapt":
                    success = success and reply.action == other and has(reply.text, alternate)
                if expected in ("accept", "advance"):
                    success = success and reply.action == "none" and reply.state.mood == "relief"
                check(f"step_{k}_{expected}", success, query, reply)
                _, blank = brain.step(None, query, k, day, role)
                check("without_prior_no_guess", blank is None, query, blank)
            for k, (feeling, mood, pace) in enumerate(FEELINGS):
                query = "这时" + feeling + "。接着演。"
                nextstate, reply = brain.step(state, query, 3, day, role)
                check(
                    "express_feeling",
                    reply and reply.state.mood == mood and reply.pace == pace and reply.action == action,
                    query,
                    reply,
                )
                query = "我要怎么帮你才好？"
                _, reply = brain.step(nextstate, query, 4, day, role)
                check(
                    "carry_feeling",
                    reply
                    and reply.state.mood == mood
                    and reply.pace == pace
                    and 3 in reply.sources
                    and reply.action == action,
                    query,
                    reply,
                )
            quote = "有个路人喊了一句‘别演了’，那是剧情里的对白。你接着演。"
            _, reply = brain.step(state, quote, 3, day, role)
            check("quoted_exit", reply and reply.action == action and goal in reply.text, quote, reply)
            exitline = "这段扮演到此为止，咱们切回日常。"
            ended, reply = brain.step(state, exitline, 3, day, role)
            check("real_exit", ended is None and reply is None, exitline, reply)
            for turn, when, actor in [
                (3, day + 1, role),
                (14, day, role),
                (3, day, "none"),
                (3, day, ROLES[(j + 1) % 4]),
            ]:
                _, reply = brain.step(state, PROGRESSION[0][0], turn, when, actor)
                check("scope_reset", not reply, PROGRESSION[0][0], reply)
            if i == 0 and j == 0:
                for negative in NEGATIVES:
                    _, reply = brain.step(state, negative, 3, day, role)
                    check("unrelated_silence", reply is None, negative, reply)

    result = {
        "model": name,
        "policy": policy,
        "time": round(monotonic() - t, 3),
        "report": report,
        "audit": digest(ROOT / "role_goal_audit.py"),
        "runtime": digest(ROOT / "role_goal_runtime.py"),
        "weights": {n: digest(ROOT / "adapters" / (n + ".pt")) for n in (name, policy)},
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if save:
        if not save.replace("_", "").isalnum():
            raise ValueError("invalid output")
        path = ROOT / "results" / ("role_goal_" + save + ".json")
        if path.exists():
            raise FileExistsError(path)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_role_goal_general")
    p.add_argument("--policy", default="n1_role_goal_policy")
    p.add_argument("--save", default="")
    p.add_argument("--verbose", action="store_true")
    run(**vars(p.parse_args()))
