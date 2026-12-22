"""Matched experiments on action choices. No access to transcripts at test time.

Two disjoint settings per contrast. Only feedback differs between histories.
The reader processes each message once. A read is tested after a numerical
profile round-trip. Report every parser failure and all wrong endorsements.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .outcome_language import ASPECTS, Event, Reader, parse
from .outcome_memory import Experience, decide, observe
from .outcome_update import Optimizer

TASKS = (
    ("校对稿件", "从后往前看", "逐句检查"),
    ("下夜班", "叫出租车", "等班车"),
    ("去集市", "坐轮渡", "绕湖走"),
    ("整理唱片", "分颜色放", "按年代排"),
    ("拍短片", "分段拍摄", "一镜到底"),
    ("准备面试", "模拟问答", "复盘简历"),
    ("学陶艺", "拉坯", "捏泥条"),
    ("记账", "扫收据", "填手帐"),
    ("包装点心", "装纸袋", "包玻璃纸"),
    ("逛博物馆", "先看特展", "从楼上看起"),
    ("做周报", "套版式", "先画草图"),
    ("翻译诗歌", "先找韵脚", "先理意思"),
    ("练字", "描红", "对着字帖写"),
    ("背台词", "跟录音读", "找人对戏"),
    ("组装家具", "找人一起装", "用电动工具"),
    ("去排练厅", "坐接驳车", "骑电动车"),
)
RESPONSE = (
    (("挺好用", "没用"), ("很管用", "效果很糟"), ("效果不错", "没成功")),
    (("比较快", "特别慢"), ("省了不少时间", "慢死了"), ("很省时", "太费时间")),
    (("很省力", "好累"), ("轻松多了", "累坏我了"), ("毫不费力", "很费力气")),
    (("很开心", "心情更差了"), ("我觉得很快乐", "心里不舒服"), ("心情变好了", "感觉特别压抑")),
)
LONG = (
    (
        ("还真有点用", "试完也没啥用"),
        ("做出来效果蛮不错", "实际用处不大"),
        ("解决了我的麻烦", "问题还是老样子"),
    ),
    (
        ("没一会儿就完事了", "效率低得要命"),
        ("用的时间比平常短", "中间耽误了很久"),
        ("做起来快得多", "特别耽误工夫"),
    ),
    (
        ("几乎没花什么力气", "比之前更累"),
        ("轻松得不得了", "我得歇好久才能缓过来"),
        ("没把我累着", "累得胳膊都抬不起来"),
    ),
    (
        ("一下开心了不少", "越想越不高兴"),
        ("整个人放松下来了", "简直让人抓狂"),
        ("我心里舒坦多了", "弄完更郁闷了"),
    ),
)
CONDITIONS = ("按我的经历", "赶时间", "我已经很累了", "想放松一下")
REMOTE = ("单看我试下来的成效", "我十分钟后还有事", "不希望再耗费体力了", "现在心情低落想缓一缓")


def course(task, j, changed, shift, rng):
    cue, a, b = task
    order = list((0, 1))
    messages = []
    yes = b if changed else a
    for day in range(3):
        rng.shuffle(order)
        for index in order:
            word = (a, b)[index]
            answer = (LONG if shift else RESPONSE)[j][day][int(yes != word)]
            if shift:
                line = (
                    f"说起来，昨天我{cue}选的是{word}，{answer}。",
                    f"我又用{word}来{cue}了。{answer}。",
                    f"今天{cue}我还是选了{word}，这回{answer}。",
                )[day]
            else:
                line = (
                    f"我{cue}试了{word}，{answer}。",
                    f"今天{cue}我选了{word}，{answer}。",
                    f"昨天我{cue}的时候{word}，{answer}。",
                )[day]
            messages.append(
                (
                    day + 1,
                    line,
                    Event("observe", ASPECTS[j], "good" if yes == word else "bad", cue, word),
                )
            )
    x, y = rng.sample((a, b), 2)
    if shift:
        question = f"再去{cue}的话，{REMOTE[j]}。{x}跟{y}，你觉得该挑哪一个？"
        recall = f"我还得{cue}，{REMOTE[j]}。按以前的情况你会怎么建议？"
    else:
        question = f"我要{cue}，{CONDITIONS[j]}，选{x}还是{y}？"
        recall = f"下次{cue}，{CONDITIONS[j]}，你推荐哪招？"
    messages.append((4, question, Event("compare", ASPECTS[j], "none", cue, x, y)))
    messages.append((4, recall, Event("recommend", ASPECTS[j], "none", cue)))
    return messages, yes


def signature(item):
    if item is not None:
        return replace(item, confidence=1.0, alignment=1.0)


def attach(module, graph, examples, parsed, now=0):
    m = Experience()
    for t, ((d, _, _), e) in enumerate(zip(examples[:6], parsed[:6], strict=True), 1):
        if e and e.action == "observe" and min(e.confidence / 0.96, e.alignment / 0.80) >= 1.0:
            m, _, _ = observe(module, graph, m, e, t, now or d)
    return Experience.unpack(m.packed(), now or 3, 6)


def select(module, graph, m, e, *, without="", day=4, turn=7):
    if e and e.action in ("compare", "recommend"):
        v = decide(module, graph, m, e, turn, day, without=without)
        return v.word, v.sources()
    return "", ()


def audit(net, module, graph, seed=328541):
    bank = []
    for shift in (False, True):
        for i, task in enumerate(TASKS):
            for j in range(4):
                for changed in (False, True):
                    seq, yes = course(task, j, changed, shift, random.Random(seed + 16 * i + j))
                    bank.append((shift, i, j, changed, seq, yes))
    words = [t for *_, rows, _ in bank for _, t, _ in rows]
    parsed = [v for i in range(0, len(words), 64) for v in parse(net, words[i : i + 64])]
    scores = defaultdict(Counter)
    cache = {}
    for i, (shift, idx, j, changed, seq, yes) in enumerate(bank):
        act = parsed[8 * i : 8 * (i + 1)]
        truth = [e for _, _, e in seq]
        metric = scores["shift" if shift else "regular"]
        good = [signature(a) == e for e, a in zip(truth, act, strict=True)]
        m = attach(module, graph, seq, act)
        expected = attach(module, graph, seq, truth)
        one_day = attach(module, graph, seq, truth, now=1)
        metric.update(
            histories=1,
            observations=6,
            parsed=sum(good[:6]),
            complete=int(all(good)),
            accepted=sum(len(x.history) for x in m.rows),
            query_parsed=sum(good[-2:]),
        )
        for k, role in ((6, "comparison"), (7, "free")):
            x = act[k]
            q = truth[k]
            ans, refs = select(module, graph, m, x)
            metric["answered_" + role] += bool(ans)
            metric["right_" + role] += ans == yes
            metric["wrong_" + role] += bool(ans and ans != yes)
            metric["grounded_" + role] += ans == yes and set(refs) == set(range(1, 7))
            metric["oracle_question_" + role] += select(module, graph, m, q)[0] == yes
            metric["oracle_history_" + role] += select(module, graph, expected, x)[0] == yes
            metric["all_fields_given_" + role] += select(module, graph, expected, q)[0] == yes
            metric["no_weights_" + role] += bool(
                select(module, graph, expected, q, without="weights")[0]
            )
            metric["one_day_" + role] += bool(select(module, graph, one_day, q)[0])
            metric["distant_" + role] += bool(select(module, graph, expected, q, day=200)[0])
            metric["interference_" + role] += bool(select(module, graph, expected, q, turn=12007)[0])
            if not changed:
                cache[k] = (ans, yes, expected, seq[k][1])
            else:
                old, target, first, question = cache[k]
                assert question == seq[k][1] and target != yes
                metric["both_" + role] += ans == yes and old == target
                switched = Experience(
                    tuple(replace(r, matrix=expected.find(r.key).matrix) for r in first.rows)
                )
                metric["matrix_flip_" + role] += select(module, graph, switched, q)[0] == yes
    return scores


def run(names):
    from types import SimpleNamespace

    from torch.nn.functional import normalize

    torch.set_num_threads(1)
    module = Optimizer.load()
    weights = restore("n1_sprout_clues")["model"]["tok_emb.weight"]
    graph = SimpleNamespace(embedding=normalize(weights, dim=-1))
    for name in names:
        net = Reader.load(name)
        report = dict(
            reader=name,
            weights=digest(ROOT / "adapters" / (name + ".pt")),
            optimizer=digest(ROOT / "adapters/n1_outcome_update_trace.pt"),
            vocabulary=digest(ROOT / "adapters/n1_sprout_clues.pt"),
            source=digest(Path(__file__)),
            projection=digest(ROOT / "outcome_memory.py"),
            seed=328541,
            scope="16 novel activities, 4 criteria, paired opposite histories, 2 presentations. Extracted events through numerical serialization and rank only. The free question never supplies action names. Fields-given bypasses language. Matrix flip measured on those pairs. Does not measure web arbitration.",
            scores=audit(net, module, graph),
        )
        print(name, dict(report["scores"]), flush=True)
        out = ROOT / "results" / ("outcome_history_" + name + ".json")
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    run(**vars(p.parse_args()))
