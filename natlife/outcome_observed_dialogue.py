"""Paired held-out conversations through Outcomes.step, without external services.

A numerical round-trip replaces the working state after day three. All turns
continue from the previous actual state even if a read failed. The expected
records are for scoring only and never passed to the live component.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn.functional import normalize

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .outcome_audit import signature
from .outcome_language import ASPECTS, Event, parse
from .outcome_memory import Experience
from .outcome_observed_audit import histories
from .outcome_runtime import Outcomes

SETTINGS = (
    ("去气象站", "爬南坡", "绕水库"),
    ("整理底片", "按胶卷分", "分盒存放"),
    ("复盘比赛", "看回放", "画战术图"),
    ("装订画册", "上胶", "穿棉线"),
)
# The two methods trade time against effort. Neither the task nor the method
# determines the preferred option. Each history gets a fresh opposite twin.
RESULTS = (
    (
        ("时间省了不少", "花了太多时间"),
        ("比从前快很多", "特别耗时"),
        ("速度挺快的", "慢得要命"),
    ),
    (
        ("相当省力", "实在是太累了"),
        ("一点都不吃力", "累得我不想动了"),
        ("力气省了好多", "很费体力"),
    ),
)


# Frozen before running this evaluation. All eight new tasks use different
# method names from the development data and the interactive dialogues.
TRANSFER_TASKS = (
    ("整理邮票", "按产地放", "按面额放"),
    ("布置摊位", "先搭棚子", "先铺地垫"),
    ("上网课", "接投影仪", "戴耳机"),
    ("去植物园", "走北门", "走东门"),
    ("编教案", "参考教材", "从练习题入手"),
    ("排舞", "数拍子", "看慢放"),
    ("拍夜景", "架三脚架", "靠着栏杆拍"),
    ("练唱歌", "先哼旋律", "直接跟唱"),
)
TRANSFER_CUES = ("只看能不能办成", "我得赶下一班车", "我已经没多少体力了", "我想让心里舒坦些")
TRANSFER_EFFECTS = (
    (
        ("效果挺让人满意", "一点成效都没有"),
        ("还蛮管用的", "一直没能解决问题"),
        ("原来的困难终于解决了", "忙活了半天也没用"),
    ),
    (
        ("用时比以前少了", "花了好长时间才做完"),
        ("很快就收工了", "耽搁了好一阵子"),
        ("时间比预想中省了不少", "慢得我都着急了"),
    ),
    (
        ("没花多少力气", "简直把我累垮了"),
        ("不需要怎么使劲", "手脚都累酸了"),
        ("做完也没觉得累", "用掉了我不少体力"),
    ),
    (
        ("感觉心里舒服了不少", "心情一下子变糟了"),
        ("真让我觉得愉快", "做完特别想哭"),
        ("比刚开始放松了些", "心里更烦了"),
    ),
)


def transfer():
    for c, a, b in TRANSFER_TASKS:
        for j, results in enumerate(TRANSFER_EFFECTS):
            for changed in (False, True):
                winner = b if changed else a
                rows = []
                for day, (good, bad) in enumerate(results, 1):
                    for method in (a, b) if day != 2 else (b, a):
                        result = good if method == winner else bad
                        line = (
                            f"我上一回{c}用的是{method}，{result}。",
                            f"昨天{c}我又试了{method}，{result}。",
                            f"回头看，这次我{c}选了{method}，{result}。",
                        )[day - 1]
                        event = Event(
                            "observe", ASPECTS[j], "good" if method == winner else "bad", c, method
                        )
                        rows.append((day, line, event))
                cue = TRANSFER_CUES[j]
                rows.extend(
                    (
                        (
                            4,
                            f"我准备{c}，{cue}，{a}和{b}你倾向于哪个？",
                            Event("compare", ASPECTS[j], "none", c, a, b),
                        ),
                        (
                            4,
                            f"{cue}。我还要{c}，能帮我拿个主意吗？",
                            Event("recommend", ASPECTS[j], "none", c),
                        ),
                    )
                )
                yield rows, winner, changed


@dataclass(frozen=True)
class Turn:
    day: int
    text: str
    status: str
    event: Event | None = None
    answer: str = ""
    sources: tuple = ()


def conversation(setting, flipped):
    context, fast, easy = setting
    if flipped:
        fast, easy = easy, fast
    a, b = setting[1:]
    q_time = f"我要{context}，我急着赶车，选{a}还是{b}？"
    q_effort = f"下次{context}，我实在没力气了，你建议用什么办法？"
    ask_time = Event("compare", "time", "none", context, a, b)
    ask_effort = Event("recommend", "effort", "none", context)
    rows = [
        Turn(1, f"昨天我表妹{context}选了{a}，特别费劲。", "ignored"),
        Turn(1, f"我并没试过{b}来{context}，只是猜它会比较快。", "ignored"),
    ]
    references = {"time": [], "effort": []}
    for day in (1, 2, 3):
        for j, (aspect, better) in enumerate((("time", fast), ("effort", easy))):
            for option in (a, b) if day != 2 else (b, a):
                sign = int(option != better)
                result = RESULTS[j][day - 1][sign]
                line = (
                    f"我{context}试了{option}，{result}。",
                    f"这次{context}我用的是{option}，{result}。",
                    f"前天我{context}时选了{option}，{result}。",
                )[day - 1]
                event = Event("observe", aspect, ("good", "bad")[sign], context, option)
                rows.append(Turn(day, line, "trial" if day < 3 else "learned", event))
                references[aspect].append(len(rows))
        if day == 1:
            rows.append(Turn(1, rows[2].text, "duplicate", rows[2].event))
            rows.append(Turn(1, q_time, "early", ask_time))
        if day == 2:
            rows.append(Turn(2, q_effort, "early", ask_effort))
    speed = tuple(references["time"])
    force = tuple(references["effort"])
    rows.extend(
        (
            Turn(4, q_time, "recommend", ask_time, fast, speed),
            Turn(
                4,
                "推荐这个办法的依据是什么？",
                "basis",
                Event("basis", "overall", "none"),
                fast,
                speed,
            ),
            Turn(4, q_effort, "recommend", ask_effort, easy, force),
            Turn(4, "按你说的做了，特别费力气。", "conflict", Event("feedback", "effort", "bad")),
        )
    )
    dispute = (len(rows) - 1, len(rows))
    rows.append(Turn(4, q_effort, "conflict", ask_effort, sources=force + dispute))
    return rows


def dialogue(model, setting, flipped):
    state = Experience()
    trace = []
    count = Counter()
    day = 0
    for turn, expected in enumerate(conversation(setting, flipped), 1):
        if day == 3 and expected.day == 4:
            state = Experience.unpack(state.packed(), day, turn - 1)
        day = expected.day
        result = model.step(state, expected.text, turn, day)
        if result:
            state = result.state
        status = result.operation["status"] if result else "ignored"
        answer = result.text if result else ""
        sources = result.sources if result else ()
        changed = bool(result and result.operation["committed"])
        event = signature(parse(model.reader, [expected.text])[0])
        matched = event == expected.event
        status_match = expected.status == status
        refs_match = not expected.sources or tuple(sorted(sources)) == expected.sources
        answer_match = not expected.answer or expected.answer in answer
        correct = status_match and refs_match and answer_match and matched
        count["turns"] += 1
        count["exact"] += correct
        count["miswrites"] += changed and not matched
        count["controls_written"] += expected.status == "ignored" and changed
        if expected.status in ("trial", "learned"):
            count["trials"] += 1
            count["exact_trials"] += changed and matched
        if expected.status == "recommend":
            count["queries"] += 1
            count["grounded"] += correct
            count["wrong_direction"] += status == "recommend" and not answer_match
        trace.append(
            {
                "turn": turn,
                "day": day,
                "input": expected.text,
                "output": answer,
                "state": status,
                "target": expected.status,
                "sources": sources,
                "correct": correct,
                "reading_correct": matched,
                "committed": changed,
            }
        )
    count["histories"] = 1
    count["both_answers"] = count["grounded"] == 2
    count["all_turns"] = count["exact"] == count["turns"]
    return count, trace


def feedback_examples():
    """A new proposal is supplied before each independent reply."""
    outcomes = (
        ("事情总算办好了", "竟然没起作用"),
        ("时间省下不少", "比原来还慢"),
        ("一点儿都不累", "真是够费力的"),
        ("我的心情好转了", "心情更低落了"),
    )
    for j, results in enumerate(outcomes):
        for k, result in enumerate(results):
            expected = Event("feedback", ASPECTS[j], ("good", "bad")[k])
            for prefix in ("按你的意见试过了", "我照你说的试了一次"):
                line = f"{prefix}，{result}。"
                yield "self", line, expected
                yield "third_party", f"同屋{prefix.removeprefix('我')}，{result}。", None
                yield "quoted", f"她的原话是『{line}』", None
                yield "denied", f"我可没说{line}", None
                yield "hypothetical", f"要是{prefix}，会不会{result}？", None
                yield "withdrawn", f"{line}不对，那是别人试的。", None
                yield "no_consent", f"这件事请不要记下来，{line}", None


def binding(model):
    # A single ideal proposal is shared by immutable branches. Gold fields
    # isolate the risk of attribution errors in the reply following a suggestion.
    context, a, b = "拼相册", "自己排版", "交给冲印店"
    state = Experience()
    for turn in range(1, 7):
        event = Event(
            "observe", "time", "good" if turn % 2 else "bad", context, a if turn % 2 else b
        )
        state = model.apply(state, event, turn, (turn + 1) // 2).state
    advice = model.apply(state, Event("compare", "time", "none", context, a, b), 7, 4)
    if not advice or advice.operation["status"] != "recommend" or a not in advice.text:
        raise ValueError("expected unambiguous initial suggestion")
    state = advice.state
    report = {}
    for kind, text, expected in feedback_examples():
        group = report.setdefault(kind, Counter())
        reply = model.step(state, text, 8, 4)
        changed = bool(reply and reply.operation["committed"])
        group["n"] += 1
        group["writes"] += changed
        exact = bool(
            changed
            and expected
            and signature(parse(model.reader, [text])[0]) == expected
            and 7 in reply.sources
            and 8 in reply.sources
            and a in reply.text
        )
        group["miswrites"] += changed and not exact
        if kind == "self":
            group["exact"] += exact
            for key, turn, day in (("expired", 10, 4), ("next_day", 8, 5)):
                control = model.step(state, text, turn, day)
                group[key + "_writes"] += bool(control and control.operation["committed"])
    return report


def evaluate(name, graph):
    model = Outcomes.load(name, graph)
    total = Counter()
    examples = []
    for index, task in enumerate(SETTINGS):
        both = True
        for flipped in (False, True):
            count, trace = dialogue(model, task, flipped)
            total.update(count)
            both = both and bool(count["both_answers"])
            if index == 0:
                examples.append({"flipped": flipped, "trace": trace})
        total["pairs"] += 1
        total["both_directions"] += both
    generality = histories(model.reader, model.optimizer, graph, transfer(), details=True)
    print(name, dict(total), generality["total"], generality["joint"], flush=True)
    return {
        "sha256": digest(ROOT / "adapters" / (name + ".pt")),
        "counts": total,
        "first_pair": examples,
        "transfer": generality,
        "binding": binding(model),
    }


def run(names):
    torch.set_num_threads(1)
    graph = SimpleNamespace(
        embedding=normalize(restore("n1_sprout_clues")["model"]["tok_emb.weight"], dim=-1)
    )
    result = {
        "scope": (
            "Four synthetic activities, two opposite histories each. Per history: three simulated days "
            "of two strategies and two criteria, duplicate, unconfirmed claims, early questions, "
            "numeric reload, recommendations, basis, correction and conflict. Each turn uses the "
            "actual resulting memory. Exact requires matching event and operation, plus intended "
            "choice and citations where specified. Separate transfer test uses eight more activities, "
            "four criteria and the strict joint history protocol. Binding uses a fixed ideal proposal "
            "before each independent language reply. No server, profile, web arbitration or real logs."
        ),
        "source": digest(Path(__file__)),
        "runtime": digest(ROOT / "outcome_runtime.py"),
        "projection": digest(ROOT / "outcome_memory.py"),
        "scorer": digest(ROOT / "outcome_observed_audit.py"),
        "voice": digest(ROOT / "adapters/n1_outcome_voice.pt"),
        "optimizer": digest(ROOT / "adapters/n1_outcome_update_trace.pt"),
        "models": {name: evaluate(name, graph) for name in names},
    }
    (ROOT / "results/outcome_observed_dialogue.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    run(**vars(p.parse_args()))
