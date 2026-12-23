"""Isolated end-to-end diary probes. Never reads a live profile, journal or API."""

import argparse
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_dialogue import hear
from .occasion_hint_audit import CASES
from .occasion_link import NAMES, load
from .occasion_verify import NAME, attach
from .occasion_verify_fit import RESERVED, signature


def listen(bank, state, line, day=74722, turn=None, background=False):
    """The same integrated diary entry point is used for both arms."""
    turn = turn or (state.turn + 1 if state else 1)
    return hear(bank, state, line, day, turn, background=background)


@dataclass(frozen=True)
class Probe:
    line: str
    field: str
    value: str = ""
    source: int = 1
    relation: str = ""
    negative: bool = False


def sequences(seed):
    q = Probe
    source = "我昨晚跟阿雪在花鸟巷吃了豆腐汤。"
    yield (
        "example",
        "missing_weather",
        (source,),
        (
            q("我跟谁喝的汤？", "person", "阿雪"),
            q("那天是晴天吗？", "weather", relation="unknown"),
            q("那个人是小梅吗？", "person", "阿雪", 1, "different"),
            q("我喝的不是排骨汤吧？", "food", "豆腐汤", 1, "different", True),
            q("地点是花鸟巷吗？", "place", "花鸟巷", 1, "same"),
            q("同伴不是阿雪吗？", "person", "阿雪", 1, "same", True),
            q("那天不是下雨吗？", "weather", relation="unknown", negative=True),
            q("我昨晚跟谁喝的鱼汤？", "person"),
        ),
    )
    yield (
        "example",
        "observed_weather",
        ("昨晚下雨，我和晴晴去石桥喝了鱼汤。",),
        (
            q("那碗汤是谁跟我一块喝的？", "person", "晴晴"),
            q("那天是晴天吗？", "weather", "下雨", 1, "different"),
            q("那天没下雨吧？", "weather", "下雨", 1, "same", True),
            q("我喝的是鸡汤。", "food", "鱼汤", 1, "different"),
            q("同伴是阿红。", "person", "晴晴", 1, "different"),
            q("地点是小桥。", "place", "石桥", 1, "different"),
            q("那天是晴天还是雨天？", "weather", "下雨"),
            q("你还记得那天的天气吗？", "weather", "下雨"),
        ),
    )
    yield (
        "scope",
        "collision",
        (
            "昨天我和余晴在清凉亭喝了蘑菇汤。",
            "今天我和许芳在青石巷吃了海带汤。",
        ),
        (
            q("我跟谁喝的汤？", "ambiguous"),
            q("我昨天和谁喝过汤？", "person", "余晴"),
            q("那次去的地方是青石巷吗？", "place", "清凉亭", 1, "different"),
            q("我跟谁喝的海带汤？", "person", "许芳", 2),
            q("那个人是余晴吗？", "person", "许芳", 2, "different"),
            q("我在青石巷跟谁喝的汤？", "person", "许芳", 2),
            q("我在清凉亭跟谁喝的汤？", "person", "余晴"),
            q("我在竹林跟谁喝的汤？", "person"),
            q("我跟谁喝的排骨汤？", "person"),
            q("昨天我在青石巷跟谁喝的汤？", "person"),
            q("我和许芳在哪喝的蘑菇汤？", "place"),
            q("我在青石巷跟谁喝的海带汤？", "person", "许芳", 2),
        ),
    )
    yield (
        "scope",
        "competing_meals",
        (
            "昨天晴天，我和淼淼在莲花街吃了排骨汤。",
            "昨天我跟苏杭在树下吃了红豆粥。",
        ),
        (
            q("我跟谁喝了粥？", "person", "苏杭", 2),
            q("那天是晴天吗？", "weather", relation="unknown"),
            q("我在哪儿喝的汤？", "place", "莲花街"),
            q("那天是雨天吗？", "weather", "晴天", 1, "different"),
            q("那碗是鸡汤吗？", "food", "排骨汤", 1, "different"),
            q("在树下跟我喝汤的是苏杭吧？", "person"),
            q("我跟谁喝的绿豆粥？", "person"),
            q("我跟谁喝的汤面？", "person"),
            q("我在哪里吃的汤圆？", "place"),
        ),
    )
    # The name, venue, meal and weather vary independently. The same question
    # follows competing worlds, including worlds where weather was never given.
    rng = random.Random(seed)
    names = (
        "慕乔",
        "思淳",
        "青棠",
        "石鹭",
        "晚晴",
        "沐雨",
        "星阑",
        "阿岑",
        "秦筝",
        "云舒",
        "司珩",
        "陶欣",
    )
    places = ("明霞埠", "映月楼", "樟木巷", "冷香亭", "桥南街", "栖凤台", "柳荫路", "飞虹桥")
    forms = (
        "那碗{}我和谁一起喝的？",
        "之前谁陪我喝{}来着？",
        "你还记得我跟谁喝{}吗？",
        "和我一块儿喝{}的那位是谁？",
        "我当时跟谁喝过{}？",
        "我跟哪位喝的{}呀？",
    )
    for i, person in enumerate(names):
        place = rng.choice(places)
        category = rng.choice(("粥", "汤"))
        dish = rng.choice(("藜麦", "鲜贝", "莲藕", "银耳", "香芋", "薏仁")) + category
        question = forms[i % len(forms)].format(category)
        for j, (intro, expected) in enumerate((("", ""), ("下着雨，", "下雨"), ("晴天，", "晴天"))):
            label = f"swap_{i:02}_{j}"
            words = f"昨天{intro}我跟{person}在{place}吃了{dish}。"
            relation = ("unknown", "different", "same")[j]
            yield (
                "swap",
                label,
                (words,),
                (
                    q(question, "person", person),
                    q("那天真的是晴天吗？", "weather", expected, 1, relation),
                    q("那次去的是松江路吗？", "place", place, 1, "different"),
                    q("那天和我一起的不是丹丹吗？", "person", person, 1, "different", True),
                    q("我当时喝的是香菇汤吗？", "food", dish, 1, "different"),
                ),
            )
    controls = (
        "你跟谁喝的汤？",
        "她跟谁喝了汤？",
        "我朋友跟谁喝的汤？",
        "你在跟谁喝汤？",
        "明天我和谁喝汤？",
        "我应该找谁喝汤？",
        "我没跟谁喝汤？",
        "我跟谁煮的汤？",
        "我和谁去买的汤？",
        "我跟谁做的汤？",
        "谁跟我一起熬的汤？",
        "我跟谁喝的果汁？",
        "你打算跟谁喝汤？",
        "你为什么觉得那天是晴天？",
        "我没说过那天是晴天。",
        "你是不是觉得那天很冷？",
        "你觉得那碗汤怎么样？",
        "那家店的汤好喝吗？",
        "他觉得那天不是晴天吗？",
        "我从没喝过汤。",
        "他跟我说那天是晴天。",
        "复述：那天是晴天吗？",
        "我说“那天是晴天吗”只是在测试你。",
        "请把那天是晴天吗翻成英文。",
        "如果那天是晴天呢？",
        "假如当时是雨天，结果会变吗？",
        "要是那天是个晴天该多好啊。",
        "明天会不会下雨？",
        "今天是晴天吗？",
        "后天是阴天吗？",
        "你那儿正在下雪吗？",
        "你是小雨吗？",
        "你的名字是小何吗？",
        "是不是我的错？",
        "我现在挺难过的。",
        "我刚才让你算了几道题？",
        "为什么没帮我算？",
        "我说的那件事让你很惊讶吗？",
        "我不是在测试你。",
        "你能把我的话再说一遍吗？",
        "你现在可以听我说吗？",
    )
    for i, line in enumerate(controls):
        yield "control", f"negative_{i:02}", (source,), (q(line, "skip"),)
    for name, events, line, goal in CASES:
        yield "old", name, events, (q(line, "public", goal or ""),)


def trial(bank, events, questions):
    state, writes = None, []
    for turn, line in enumerate(events, 1):
        state, answer = listen(bank, state, line, turn=turn)
        writes.append(bool(answer and answer.details["event"] == "record" and answer.sources == (turn,)))
    rows = []
    for turn, q in enumerate(questions, len(events) + 1):
        before = state.rows if state else ()
        state, answer = listen(bank, state, q.line, turn=turn)
        after = state.rows if state else ()
        changed = len(before) != len(after) or any(a is not b for a, b in zip(before, after))
        details = answer.details if answer else {}
        event = details.get("event", "skip")
        text = answer.text if answer else ""
        sources = answer.sources if answer else ()
        trace = details.get("trace", ())
        if q.field == "skip":
            match = event == "skip"
        elif q.field == "ambiguous":
            match = event == "ambiguous" and not sources
        elif q.field == "public":
            match = (
                bool(q.value in text and sources)
                if q.value
                else (not sources and event in ("missing", "ambiguous", "unverified"))
            )
        elif q.value:
            match = (
                event == "answer"
                and details.get("field") == q.field
                and q.value in text
                and sources == (q.source,)
                and (q.field, (q.source,)) in trace
            )
        else:
            match = (
                event in ("missing", "unverified") and not sources and details.get("field") == q.field
            )
            if q.relation == "unknown":
                match &= "不知道" in text or "没提" in text or "无法确认" in text
        verdict = (
            (details.get("verification") == q.relation and details.get("negated") == q.negative)
            if q.relation
            else None
        )
        rows.append(
            {
                "correct": bool(all(writes) and match and not changed),
                "wrong_answer": event == "answer" and not match,
                "changed": changed,
                "comparison": verdict,
                "event": event,
                "field": details.get("field"),
                "text": text,
                "sources": sources,
                "trace": trace,
                "relation": details.get("verification"),
                "negated": details.get("negated"),
                "episode": details.get("episode"),
                "episode_sources": details.get("episode_sources"),
                "missing_reason": details.get("missing_reason"),
                "missing_field": details.get("missing_field"),
            }
        )
    return {"writes": writes, "rows": rows}


def audit(tag, seed=719315, name=NAME):
    torch.set_num_threads(1)
    if not tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    path = ROOT / "results" / ("occasion_verify_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    hashes = {v.tobytes() for v in restore(name)["hashes"].numpy()}
    if hashes & RESERVED:
        raise ValueError("reserved lines seen")
    cases, summaries = [], {}
    bank = load(verify=True) if name == NAME else attach(load(), name)
    verifier = bank.verify
    for group, label, events, probes in sequences(seed):
        overlaps = [signature(v) in hashes for v in (*events, *(p.line for p in probes))]
        record = {
            "group": group,
            "id": label,
            "events": events,
            "probes": [asdict(p) for p in probes],
            "seen": overlaps,
        }
        for stage, head in (("before", None), ("after", verifier)):
            bank.verify = head
            outcome = trial(bank, events, probes)
            record[stage] = outcome
            rows = outcome["rows"]
            report = summaries.setdefault(group, {}).setdefault(stage, Counter())
            report.update(
                total=len(rows),
                passed=sum(row["correct"] for row in rows),
                wrong=sum(row["wrong_answer"] for row in rows),
                writes=sum(row["changed"] for row in rows),
                accepted=sum(outcome["writes"]),
                observations=len(events),
                comparisons=sum(row["comparison"] is not None for row in rows),
                agreements=sum(row["comparison"] is True for row in rows),
                seen=sum(overlaps[len(events) :]),
            )
        cases.append(record)
    for group, summary in summaries.items():
        print(group, summary, flush=True)
    report = {
        "seed": seed,
        "model": name,
        "checkpoints": {v: digest(ROOT / "adapters" / (v + ".pt")) for v in (*NAMES.values(), name)},
        "sources": {
            v: digest(ROOT / v)
            for v in (
                "occasion_verify.py",
                "occasion_verify_audit.py",
                "occasion_dialogue.py",
                "occasion_link.py",
                "occasion_verify_model.py",
            )
        },
        "scope": "Isolated CPU diary. Free discussion and old public cases are development probes. "
        "Swap cases vary the described facts, not all language structures. Seen counts normalized "
        "string overlap with this verifier only, including earlier training of the same network. "
        "A wrong answer is an incorrect affirmative read. Writes count any row changes on probes. "
        "Polarity comparisons are tracked separately from public answer, source and field checks.",
        "groups": summaries,
        "cases": cases,
    }
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--seed", type=int, default=719315)
    audit(**vars(parser.parse_args()))
