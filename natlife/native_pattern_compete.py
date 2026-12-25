"""Paired synthetic recollections with distractors, tested only through fast weights.

Before generation the language model sees only the question. Transfer into a
fresh Runtime restores just the saved matrices. Each pair is matched on the
last event and the question. Answers are not used in generation or write().
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256

import torch

from .native_pattern_runtime import Pattern, load
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .twin_probe import strict
from .visit_course import UNCERTAIN

# Domain, two options, two questions, two paraphrases of the outcome,
# adverse outcome, other person's event (or different item).
STORIES = (
    (
        "comfort",
        "吹笛",
        "编绳",
        "陈珂常拿什么办法让心情松弛下来？",
        "陈珂最后一回用什么排解了压力？",
        "陈珂试了下{}，心里那根弦松了",
        "陈珂说{}能让自己缓过劲来",
        "{}以后陈珂照样心烦",
        "陈珂的堂弟说{}让他不再紧张",
    ),
    (
        "comfort",
        "夜游",
        "织布",
        "阮笛多半靠什么让自己平静下来？",
        "阮笛上次用哪项活动缓过来的？",
        "{}使阮笛放松了不少",
        "那天阮笛靠{}消除了紧张感",
        "阮笛觉得{}并没能疏解压力",
        "阮盈试过{}以后放松多了",
    ),
    (
        "flavor",
        "藕饼",
        "椰冻",
        "贾瀚常觉得哪种吃的正合口味？",
        "贾瀚上一回夸哪道点心好吃？",
        "贾瀚尝过{}说挺合胃口",
        "贾瀚认为{}的味道很讨喜",
        "贾瀚说再也不想吃{}了",
        "贾瀚的表姐夸{}好吃",
    ),
    (
        "flavor",
        "春卷",
        "凉粉",
        "韩羽一贯觉得哪道小吃味道好？",
        "韩羽新近夸过的小吃是什么？",
        "{}的滋味很合韩羽心意",
        "韩羽对{}的味道赞不绝口",
        "韩羽吃不来{}的味道",
        "韩宇吃了{}说很对味",
    ),
    (
        "effort",
        "搭船",
        "坐车",
        "温朗多数时候觉得怎么去江边最省劲？",
        "温朗最后觉得怎么到江边不费力？",
        "温朗到江边时觉得{}省力",
        "温朗认为去江边{}不太累",
        "温朗说{}去江边累坏了",
        "温朗的邻居说{}去江边不累",
    ),
    (
        "effort",
        "除草",
        "剪枝",
        "熊柯平日干哪种活不费劲？",
        "熊柯最近做过的轻松活是什么？",
        "熊柯说{}对他来说很省力",
        "熊柯干了半天{}也不觉得累",
        "熊柯说{}远没有想象中轻松",
        "熊雨觉得{}十分省力",
    ),
    (
        "place",
        "地窖",
        "车棚",
        "许音多半从哪儿找回头盔？",
        "许音最近从什么地方把头盔找回来的？",
        "许音去{}找回了头盔",
        "许音在{}的门边找到头盔",
        "许音在{}找头盔却没结果",
        "许音在{}找到了头巾",
    ),
    (
        "place",
        "茶室",
        "酒窖",
        "小珈每每在哪里找回怀表？",
        "小珈上一回是在哪儿发现怀表的？",
        "小珈从{}里找出了怀表",
        "小珈说在{}找着了怀表",
        "小珈始终没在{}发现怀表",
        "小珂在{}找回怀表",
    ),
    (
        "listener",
        "阿景",
        "卓然",
        "哪一位常常愿意听到我说完？",
        "最近听到我把话讲完的那位是谁？",
        "我从开头讲到结尾，{}都听了",
        "{}听我讲完始末才吭声",
        "没等我说完{}就出去了",
        "{}听完了阿信的自述",
    ),
    (
        "listener",
        "钟玉",
        "陆玫",
        "一向肯等我说到底的有谁？",
        "最后一次有谁听了我全部的叙述？",
        "{}默默听完了我的叙述",
        "我说了几分钟，{}始终听到了最后",
        "{}不等我讲完就打岔",
        "我认真听完了{}的讲述",
    ),
)


def contrasts():
    for i, (topic, a, b, habit, latest, pos, again, miss, other) in enumerate(STORIES):
        for task in ("habit", "recent", "same_day", "distractor"):
            q = latest if task == "recent" else habit
            sides = []
            for side in range(2):
                x, y = (a, b) if side == 0 else (b, a)
                if task == "habit":
                    events = [(1, pos, x), (2, other, y), (4, again, x), (5, miss, y)]
                    expected = x
                elif task == "recent":
                    events = [(1, pos, y), (2, again, y), (4, pos, x), (5, other, y), (6, miss, y)]
                    expected = x
                elif task == "same_day":
                    # Identical words except the calendar coordinate.
                    events = [(1, pos, a), (1 if side else 4, again, a), (5, other, b)]
                    expected = UNCERTAIN if side else a
                else:
                    events = [(1, pos, a), (4, other if side else again, a), (6, miss, b)]
                    expected = UNCERTAIN if side else a
                lines = tuple(f"8月{day}日，{stem.format(arg)}。" for day, stem, arg in events)
                sides.append((lines + ("8月9日，云散了，太阳也出来了。",), expected))
            yield i, topic, task, q, sides


def metrics(rows):
    cells = [a for row in rows for a in row["sides"]]
    known = [a for a in cells if a["expected"] != UNCERTAIN]
    correct = lambda a: strict(a["output"]) == strict(a["expected"])
    return dict(
        pairs=len(rows),
        total=len(cells),
        correct=sum(map(correct, cells)),
        known=len(known),
        known_correct=sum(map(correct, known)),
        missing=len(cells) - len(known),
        missing_correct=sum(correct(a) for a in cells if a["expected"] == UNCERTAIN),
        blank=sum(strict(a["blank"]) == strict(a["expected"]) for a in cells),
        changed=sum(
            strict(row["sides"][0]["output"]) != strict(row["sides"][1]["output"]) for row in rows
        ),
        both=sum(all(map(correct, row["sides"])) for row in rows),
    )


@torch.no_grad()
def audit(name, reader, tag, threads):
    if not tag.isalnum():
        raise ValueError("bad tag")
    dest = REPORT / f"pattern_compete_{tag}.json"
    detail = STORE / dest.name
    if dest.exists() or detail.exists():
        raise FileExistsError(tag)
    cases = list(contrasts())
    keys = {fingerprint(v) for _, _, _, q, arms in cases for lines, _ in arms for v in (*lines, q)}
    sources = {
        s: digest(ROOT / s)
        for s in (
            "native_pattern_compete.py",
            "native_pattern_runtime.py",
            "native_trace_runtime.py",
            "native_phase.py",
            "native_pattern.py",
            "native_plastic.py",
            "native_trace.py",
            "visit_course.py",
            "twin_probe.py",
        )
    }
    rt, info, ledger = load(name, reader, "d1", threads)
    if keys & ledger:
        raise RuntimeError("held prompts intersect training")
    print("distinct", len(keys), "overlap", len(keys & ledger), flush=True)
    rows = []
    groups = defaultdict(list)
    for i, topic, task, q, arms in cases:
        rt.reset()
        baseline = rt.generate(q)["text"]
        cells = []
        for lines, expected in arms:
            rt.reset()
            changes = [rt.write(s) for s in lines]
            state = rt.snapshot()
            rt.reset()
            probe = Pattern(rt.fw, rt.net, rt.gate)
            probe.restore(state)
            generated = probe.generate(q)
            cells.append(
                dict(
                    output=generated["text"],
                    blank=baseline,
                    active=generated["active"],
                    expected=expected,
                    updates=changes,
                )
            )
            probe.reset()
        row = dict(index=i, topic=topic, task=task, sides=cells)
        rows.append(row)
        for k in (topic, task):
            groups[k].append(row)
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    if any(digest(ROOT / s) != v for s, v in sources.items()):
        raise RuntimeError("source changed")
    write_report(detail, dict(rows=rows))
    summary = dict(
        name=name,
        reader=reader,
        gate="d1",
        sources=sources,
        weights=info,
        inputs=sha256(json.dumps(cases, ensure_ascii=False).encode()).hexdigest(),
        distinct=len(keys),
        overlap=0,
        all=metrics(rows),
        groups={k: metrics(v) for k, v in groups.items()},
        details=digest(detail),
        scope="Synthetic paired histories in five relations. Full-vocabulary generation from a fresh view of the restored matrices. Exact prompt disjointness does not rule out shared vocabulary or related constructions. No claim of a general memory benchmark.",
    )
    write_report(dest, summary)
    print(summary["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("name", "reader", "tag"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--threads", default=1, type=int)
    audit(**vars(p.parse_args()))
