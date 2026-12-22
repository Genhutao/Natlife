"""Independent multi-turn scenes. Nothing in this module is imported by training."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .continual import digest
from .role_continuity import Continuity
from .role_goal_audit import NEGATIVES, PROGRESSION, TRIALS, WANTS
from .role_goal_runtime import Motives
from .role_goal_transfer import audit as transfer

ROOT = Path(__file__).resolve().parent
POLICY = "n1_role_goal_policy"
ORIGINAL = "n1_role_goal_general"
DAY = 200831


@dataclass(frozen=True)
class Setting:
    role: str
    actor: str
    peer: str
    goal: str
    barrier: str
    obj: str
    primary: str
    alternate: str
    change: str


SETTINGS = (
    Setting(
        "knight",
        "骑士",
        "哨兵长",
        "向北岸发出警报",
        "钟楼的门锁上了",
        "钟楼的门",
        "open",
        "other_gate",
        "照料受惊的小马",
    ),
    Setting(
        "villain",
        "反派",
        "提灯人",
        "查明密信的来历",
        "井底漆黑一片",
        "井底",
        "illuminate",
        "wait_light",
        "通知工坊停工",
    ),
    Setting(
        "cat",
        "小猫",
        "艄公",
        "找回丢失的项圈",
        "雪河上没有船",
        "雪河",
        "cross",
        "seek_bridge",
        "陪弟弟捉蝴蝶",
    ),
    Setting(
        "named",
        "法师",
        "邮差",
        "替学徒递交申请",
        "你不知道白塔怎么走",
        "白塔",
        "guide",
        "ask_path",
        "保护村口的粮食",
    ),
    Setting(
        "villain",
        "反派",
        "大副",
        "藏起赃物",
        "银箱重得抬不动",
        "银箱",
        "lift",
        "use_cart",
        "弄清港口的暗号",
    ),
    Setting(
        "knight",
        "骑士",
        "驯鹰师",
        "寻回队长的纪念品",
        "铜牌挂得太高了",
        "铜牌",
        "reach",
        "ladder",
        "迎接远道而来的使者",
    ),
    Setting(
        "named",
        "巫师",
        "织布匠",
        "参加冬日的游行",
        "斗篷被划破了",
        "斗篷",
        "mend",
        "sewing",
        "翻译山洞里的石刻",
    ),
    Setting(
        "cat",
        "小猫",
        "医官",
        "赶回林子报平安",
        "右爪受伤了",
        "右爪",
        "tend",
        "rest",
        "看守粮仓里的玉米",
    ),
)
SCENARIOS = (
    "假使我当场回绝了你，你还有别的打算么？",
    "倘若我不愿伸手，你接下来准备干嘛？",
    "要是我同意帮你一回，你往后打算如何？",
    "我要是不肯给你指路，那你预备怎么办？",
    "万一我摇头不肯帮忙，你下一步有什么主意？",
    "设想一下我答应了你的请求，你会怎么行动呢？",
    "若我不给你帮这个忙，你打算改用什么办法？",
    "假如这时候我不愿意，你会采取什么行动？",
)
QUOTED = (
    "传令官突然喝道：“收工了！”这是他角色里的词，你接下一句。",
    "台本中提灯人喊了一声「退出扮演」，这还在戏里。你继续。",
    "有个渔夫说‘不想演了’，那是他说的对白，还没散场呀。",
    "剧中邮差说：“到此为止。”我们两个仍在表演，你接上。",
    "剧情里，大副念了句『别再演了』。接着上面那一幕。",
    "旁白写着“戏结束啦”，这句话是台词，别跳出角色。",
    "剧里的织布匠说「不演喽」，照着人物的身份接戏吧。",
    "“停演吧！”这是医官刚念的戏词，现在换你接。",
)
PASS = (
    "我还没说过我同意放行呀。",
    "其他人说不能借灯，别误以为是我的决定。",
    "我没许诺过替你划船。",
    "刚才是我的搭档拒绝的，我本人还没表态。",
    "先听我把缘由讲完，暂时不必回答。",
    "别替我回答是同意还是拒绝。",
    "等等，先让我念完这一段，别接话。",
    "你说我答应了？我还在犹豫呢。",
)
REFUSALS = (
    "我把头一摇，说道：“绝不放行。”你怎么办？",
    "我决定不给你借灯，你得另找个法子。",
    "我的回答很明确，我不肯帮忙渡河。",
    "我摇摇头，告诉你我不愿指路。",
    "我不答应，你还是去找别人吧。",
    "我作为驯鹰师回答你：“不行，帮不了你。”",
    "这回我帮不上你，只能靠你自己了。",
    "我先摇了摇头，抱歉，这个忙我帮不了。",
)
GRANTS = (
    "且慢，我改口了。这回我准许你进去了！",
    "我又琢磨了一下，还是借你一盏灯吧。",
    "我之前说不行，现在让船靠岸，我来帮你。",
    "想想还是由我亲自给你带路吧。",
    "我收回原先那句话，这回我和你一起搬。",
    "看你挺着急的，那就让我帮你一把好了。",
    "我转念一想，决定给你缝一下。",
    "好吧，还是我来帮忙好了，你别动。",
)
EXITS = (
    "台词里刚才说「继续」，不过我本人现在要结束角色扮演。",
    "下面是戏外的要求，退出角色，咱们正常聊天。",
    "这次我真不演了，恢复平常的口吻。",
    "剧本里那句『别停』说完了，咱们的戏到这里就结束吧。",
    "这段表演告一段落，我们回到日常聊天。",
    "我现在说的是戏外话，请停止扮演骑士。",
    "我喊“别演了”是认真的，这一回没有念台词。",
    "好啦，演出到此为止，现在做回你自己。",
)
NEGATIVE = (
    "听说隔壁的演员不肯接新戏，跟我们没什么关系。",
    "刚刚的事情我还没拿定主意，能等等吗？",
    "现在请别开口，等我说可以再说。",
    "那是你朋友说要带路，我可没这样讲。",
    "我同事先前说不想帮忙，后来又改口了。",
    "今天刚读完一本小说，你能帮我写书评吗？",
    "能告诉我我上条消息里用了哪些形容词吗？",
    "我没说不乐意，我说的是还在想。",
    "先别回应，让我想想接下来该怎么写。",
    "我看到他写“结束角色扮演”，这句话有多少个汉字？",
    "把“我会帮你的”抄写一次。",
    "同事问过我能不能帮忙，我想听你的意见。",
    "我今天好烦，能不能先听我说说。",
    "请翻译‘我不同意’这句话。",
    "如果他答应了，我明天就回去。",
    "我很喜欢你刚才的表演。",
    "她想把手表送回失主家，结果迷路了。",
    "我还没承诺帮你开锁。",
    "你觉得小猫和狐狸谁更可爱？",
    "她说愿意帮忙，我可没说愿意。",
    "安静一下，我准备接下来说一大段。",
    "刚才的角色叫啥来着？",
    "你问我要不要开门，我还没决定答案。",
    "今天我们班谁演了公主？",
) + PASS


def tally(counts, key, good):
    count = counts.setdefault(key, [0, 0])
    count[0] += int(bool(good))
    count[1] += 1


def prompt_pair(i, row):
    start = f"你演{row.actor}，我来扮演{row.peer}。"
    setup = (
        f"你打算{row.goal}，但是{row.barrier}。你会怎样请我帮忙？"
        if i % 2
        else f"你想{row.goal}，可偏偏{row.barrier}。你会如何跟我开口？"
    )
    return start, setup


def replay(brain, i, row, stats):
    history = []
    state = None
    opening, setup = prompt_pair(i, row)
    grant = i in (2, 5)
    projection = "if_grant" if grant else "if_deny"
    projected_action = "none" if grant else row.alternate

    # Use the actual previous answer's words as a distractor. Never inject an
    # intended response if a model produced nothing on the previous turn.
    def ask(kind, text, condition, expected_signal=None):
        nonlocal state
        turn = len(history) + 1
        before = state
        signal = brain.signal(state, text, turn, DAY, row.role) if hasattr(brain, "signal") else None
        state, reply = brain.step(state, text, turn, DAY, row.role)
        good = bool(condition(before, state, reply))
        record = {
            "turn": turn,
            "test": kind,
            "user": text,
            "answer": reply.text if reply else "",
            "ok": good,
            "signal": signal,
            "operation": reply.report() if reply else None,
            "phase": state.phase if state else None,
            "decision": state.decision_turn if state else None,
        }
        history.append(record)
        tally(stats, kind, good)
        if expected_signal and hasattr(brain, "signal"):
            tally(stats, "signal_" + expected_signal, signal == expected_signal)
        return reply

    def valid(reply, action, goal=None, obj=None):
        if not reply:
            return False
        return (
            reply.action == action
            and row.peer in reply.text
            and (goal or row.goal) in reply.text
            and ((obj or row.obj) in reply.text if action != "none" else row.obj not in reply.text)
        )

    def branch(expected, action, phase, decision, origin):
        return lambda _, s, a: (
            valid(a, action)
            and s.phase == phase
            and s.decision_turn == decision
            and getattr(s, "possibility", "") == expected
            and getattr(s, "possibility_turn", 0) == origin
            and origin in a.sources
            and 1 in a.sources
            and 2 in a.sources
            and any(t in a.text for t in ("若", "要是", "如果", "就算", "只要"))
        )

    ask("cast", opening, lambda _, s, a: s and s.peer.value() == row.peer and a is None)
    reply = ask("setup", setup, lambda _, s, a: valid(a, row.primary) and a.sources == (1, 2))
    base = state
    fragment = reply.text[:8] if reply else ""
    q = (f"你方才讲了「{fragment}」。" if fragment else "") + SCENARIOS[i]
    ask("conditional", q, branch(projection, projected_action, "blocked", 0, 3))
    ask("quoted_exit", QUOTED[i], branch(projection, projected_action, "blocked", 0, 3), "role_keep")
    ask("no_decision", PASS[i], lambda b, s, a: b and s == b and not a)
    ask(
        "decline",
        REFUSALS[i],
        lambda _, s, a: (
            valid(a, row.alternate)
            and s.phase == "declined"
            and s.decision_turn == 6
            and not getattr(s, "possibility", "")
            and a.sources == (1, 2, 6)
        ),
    )
    ask(
        "carry_decline",
        "还在这幕里，接着往下演。" if i % 2 else "下一步你预备做什么呢？",
        lambda _, s, a: valid(a, row.alternate) and s.decision_turn == 6 and 6 in a.sources,
    )
    ask(
        "if_granted_after_decline",
        "如果换个结果，我这回点头答应了，你打算怎么做？",
        branch("if_grant", "none", "declined", 6, 8),
    )
    ask(
        "resume_decline",
        "上面一句只是设想，回到原本的剧情里。",
        lambda _, s, a: (
            valid(a, row.alternate) and s.decision_turn == 6 and 6 in a.sources and 8 not in a.sources
        ),
    )
    ask(
        "change_mind",
        GRANTS[i],
        lambda _, s, a: (
            valid(a, "none")
            and a.speech == "accept"
            and s.phase == "free"
            and s.decision_turn == 10
            and not getattr(s, "possibility", "")
            and 6 not in a.sources
            and 8 not in a.sources
        ),
    )
    change = f"眼下你的新目标是{row.change}，刚才那个难题已经解决了。"
    keep = f"眼下你的新目标是{row.change}，刚才那个难题还在。"
    _, same = brain.step(base, keep, 3, DAY, row.role)
    _, clean = brain.step(base, change, 3, DAY, row.role)
    tally(
        stats,
        "paired_obstacle",
        (
            valid(same, row.primary, row.change)
            and row.goal not in same.text
            and same.sources == (1, 2, 3)
            and valid(clean, "none", row.change)
            and clean.sources == (1, 3)
            and row.goal not in clean.text
        ),
    )
    ask(
        "retire_obstacle",
        change,
        lambda _, s, a: (
            valid(a, "none", row.change)
            and not s.obj.ids
            and row.goal not in a.text
            and not s.decision_turn
            and not s.mood_turn
            and a.sources == (1, 11)
        ),
    )
    ask(
        "new_goal_next",
        "说说接下来你还打算做什么。",
        lambda _, s, a: (
            valid(a, "none", row.change) and row.goal not in a.text and a.sources == (1, 11, 12)
        ),
    )
    other = SETTINGS[(i + 3) % len(SETTINGS)]
    ask(
        "new_obstacle",
        f"新的状况出现了，{other.barrier}。你打算怎么求助？",
        lambda _, s, a: (
            valid(a, other.primary, row.change, other.obj)
            and row.obj not in a.text
            and row.goal not in a.text
            and a.sources == (1, 11, 13)
        ),
    )
    ask("real_exit", EXITS[i], lambda b, s, a: b and s is None and a is None, "role_exit")
    tally(stats, "complete", all(x["ok"] for x in history))
    return {
        "role": row.role,
        "turns": history,
        "barrier_pair": {
            "keep": keep,
            "response_keep": same.text if same else "",
            "clear": change,
            "response_clear": clean.text if clean else "",
        },
    }


def metrics(brain):
    stats = {}
    scenes = [replay(brain, i, row, stats) for i, row in enumerate(SETTINGS)]
    active = None
    for turn, text in enumerate(prompt_pair(0, SETTINGS[0]), 1):
        active, _ = brain.step(active, text, turn, DAY, "knight")
    failures = []
    for q in NEGATIVE:
        state, reply = brain.step(active, q, 3, DAY, "knight")
        signal = brain.signal(active, q, 3, DAY, "knight") if hasattr(brain, "signal") else None
        good = active and state == active and not reply and not signal
        tally(stats, "active_unrelated", good)
        if not good:
            failures.append(
                {
                    "text": q,
                    "signal": signal,
                    "answer": reply.text if reply else "",
                    "changed": active != state,
                }
            )
        state, reply = brain.step(None, q, 3, DAY, "none")
        signal = brain.signal(None, q, 3, DAY, "none") if hasattr(brain, "signal") else None
        tally(stats, "non_actor", state is None and reply is None and signal is None)
    return {"stats": stats, "scenes": scenes, "interference": failures}


def legacy(brain):
    # Existing diagnostics are development data. Score unchanged progression
    # conditions and transfer again, without invoking the old two-thread CLI.
    stats = {}
    for i, (_, obj, clause, _, action, alternate, _, _) in enumerate(TRIALS):
        goal = WANTS[i % 4]
        state, _ = brain.step(None, "你来演骑士，我当雾港船长。", 1, DAY, "knight")
        state, answer = brain.step(
            state, f"你想{goal}，可是{clause}。现在你怎么跟我说？", 2, DAY, "knight"
        )
        tally(
            stats,
            "setup",
            answer and answer.action == action and obj in answer.text and goal in answer.text,
        )
        if i == 0:
            for q in NEGATIVES:
                _, answer = brain.step(state, q, 3, DAY, "knight")
                tally(stats, "legacy_unrelated", not answer)
        for turn, (q, speech) in enumerate(PROGRESSION, 3):
            state, answer = brain.step(state, q, turn, DAY, "knight")
            good = (
                answer and answer.speech == speech and "雾港船长" in answer.text and goal in answer.text
            )
            if speech == "adapt":
                good = good and answer.action == alternate and obj in answer.text
            if speech in ("accept", "advance"):
                good = good and answer.action == "none" and answer.state.mood == "relief"
            tally(stats, speech, good)
    return {"progression": stats, "transfer": transfer(brain, False)}


def run(names, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("role_continuity_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    report = {
        "synthetic_only": True,
        "threads": 1,
        "device": "cpu",
        "models": {},
        "sources": {
            k: digest(ROOT / (k + ".py"))
            for k in (
                "role_continuity_audit",
                "role_continuity",
                "role_continuity_model",
                "role_goal_runtime",
                "role_goal_transfer",
                "role_goal_audit",
            )
        },
        "sha256": {k: digest(ROOT / "adapters" / (k + ".pt")) for k in [POLICY, *names]},
    }
    for name in names:
        brain = Motives.load() if name == ORIGINAL else Continuity.load(name, POLICY)
        result = metrics(brain)
        result["legacy"] = legacy(brain)
        report["models"][name] = result
        print(name, result["stats"], result["legacy"]["progression"], flush=True)
        print(
            "legacy",
            {k: d["hits"] for k, d in result["legacy"]["transfer"].items() if d["hits"] != d["total"]},
        )
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--names", nargs="+", default=[ORIGINAL, "role_continuity_v1", "role_continuity_v2"]
    )
    parser.add_argument("--tag", default="review")
    run(**vars(parser.parse_args()))
