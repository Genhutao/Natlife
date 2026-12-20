"""Independently labelled Chinese intents and model-in-the-loop response, source and idle probes."""

import argparse
import json
import random
from collections import Counter
from datetime import date

import torch

from .concept_train import ROOT
from .continual import digest
from .deliberation_train import batch
from .dialogue_holdout import CHAINS, HOLDOUT
from .dialogue_state import SIGNALS
from .neural_dialogue import Conversation, NeuralDialogue, voice_for
from .timeline import batch_text
from .turn_overlap import overlaps

START = date(2028, 2, 28)
# Each row asserts a fact about the reply, beyond its act label.
TRACES = [
    [
        ("你好喵", "greet", (), None),
        ("你爱我吗", "affection", ("爱", "喜欢", "心意"), 2),
        ("回答我呀", "affection", ("爱", "喜欢", "心意"), 2),
    ],
    [
        ("可以当我的情感伙伴吗", "companion", ("好", "可以", "愿意", "当然", "行"), 1),
        ("你可以理解我的话吗", "understand", ("理解", "懂", "明白"), 2),
        ("你回答能或者不能就行", "yes", ("能",), 2),
    ],
    [("你能看到我的书桌吗", "see", ("不", "没", "文字"), 1), ("只用能不能来回答", "no", ("不能",), 1)],
    [
        ("请你扮演一只小猫。", "cat", ("猫", "喵"), 1),
        ("喜欢我嘛喵", "affection", ("喜欢",), 2),
        ("！", "surprise", ("喵", "耳朵"), 2),
        ("没让你回来呀", "role_keep", ("喵", "尾巴"), 1),
        ("别演了", "role_exit", (), 5),
    ],
    [
        ("可以扮演咏汐嘛", "named", ("咏汐",), 1),
        ("你叫什么名字？", "identity", ("咏汐",), 1),
        ("改演顾轻寒", "named", ("顾轻寒",), 3),
        ("我没有让你退场呀", "role_keep", ("顾轻寒",), 3),
    ],
    [
        ("扮演一个大反派吧", "villain", (), 1),
        ("你是谁", "identity", ("王", "城"), 1),
        ("你喜欢我吗？", "affection", ("喜欢", "王位"), 3),
        ("恢复正常", "role_exit", (), 4),
    ],
    [
        ("我有点失落", "sad", (), 1),
        (None, "reflect", ("难受", "难过"), 1),
        (None, "quiet", (), None),
        ("我只是想找个人听我说", "listen", (), 2),
        ("我希望你能给点建议", "advice", ("难过",), 1),
    ],
    [
        ("我明天要面试，好紧张", "anxious", (), 1),
        ("你觉得我该怎么办", "advice", ("担心",), 1),
        ("我已经好多了", "relieved", (), 3),
        (None, "reflect", ("好些",), 3),
    ],
    [
        ("我今天中午跟阿秋一起吃了香菇面。", "noted", (), 1),
        (None, "recall", ("香菇面",), 1),
        ("今天午餐我吃的是什么？", "recall", ("香菇面",), 1),
        ("你刚刚想起了什么？", "recall", ("香菇面",), 1),
    ],
    [
        ("我把照片放在箱子。", "noted", (), 1),
        ("箱子在书房。", "noted", (), 2),
        ("照片在哪个房间？", "recall", ("书房",), 2),
    ],
    [
        ("上次的测试失败了", "task_fail", (), 1),
        (None, "check", (), 1),
        (None, "plan", (), 1),
        (None, "compose", (), 1),
        (None, "quiet", (), None),
    ],
    [("先别打扰我", "silence", (), 1), (None, "quiet", (), None), (None, "quiet", (), None)],
    [("终于完成啦，先收工", "task_done", (), 1), (None, "quiet", (), None)],
    [("我没有啊", "deny", (), 1), ("？？？", "reason", (), 1)],
]


@torch.inference_mode()
def transitions(policy):
    outputs = {}
    for name in ("", "focus", "concept", "affect", "feedback", "state", "review", "routine"):
        rng = random.Random(381303)
        counts = Counter()
        n = 0
        for _ in range(12):
            signals, y, _, _ = batch(rng, 32, 16)
            state = policy.start(len(signals[0]))
            for inputs, labels in zip(signals, y, strict=True):
                out = policy(inputs, state, ablate=name)
                state = out.mind
                joint = torch.ones(len(labels), dtype=torch.bool)
                n += len(labels)
                for i, k in enumerate(("mood", "role", "style", "move", "channel", "evidence")):
                    ok = getattr(out, k).argmax(-1) == labels[:, i]
                    counts[k] += int(ok.sum())
                    joint &= ok
                idle = inputs[:, SIGNALS.index("idle")] > 0
                counts["all"] += int(joint.sum())
                counts["idle"] += int(idle.sum())
                counts["idle_all"] += int((joint & idle).sum())
        outputs[name or "full"] = dict(n=n, **counts)
    return outputs


@torch.inference_mode()
def run(version, associative=False):
    torch.set_num_threads(2)
    system = NeuralDialogue.load(version, associative=associative)
    checkpoints = (
        version,
        "n1_mind",
        voice_for(version),
        "n1_mixture",
        "n1_voice",
        "n1_contrast",
        "n1_cue",
    )
    if associative:
        checkpoints += ("n1_calendar_route", "n1_focused_link", "n1_link_match")
    report = dict(weights={name: digest(ROOT / "adapters" / (name + ".pt")) for name in checkpoints})
    groups = {
        "intent": [(s, k) for k, examples in HOLDOUT.items() for s in examples],
        "chain_intent": [item for seq in CHAINS for item in seq],
    }
    seen, near, counts = overlaps(
        version, [s for rows in groups.values() for s, k in rows], links=associative
    )
    report["input_streams"] = counts
    for name, inputs in groups.items():
        rows = [r for r in inputs if r[0] not in seen]
        preds = system.encoder.sense(*batch_text([q for q, k in rows]))[0]
        counts = Counter()
        failures = []
        for (q, target), vec in zip(rows, preds, strict=True):
            predicted = SIGNALS[int(vec.argmax())]
            if predicted == target:
                counts[target] += 1
            else:
                failures.append(
                    dict(target=target, observed=predicted, score=round(float(vec.max()), 4))
                )
        clean = [
            SIGNALS[int(vec.argmax())] == k
            for (q, k), vec in zip(rows, preds, strict=True)
            if q not in near
        ]
        report[name] = dict(
            n=len(rows),
            skipped=len(inputs) - len(rows),
            correct=sum(counts.values()),
            by_category=counts,
            errors=failures,
            normalized_n=len(clean),
            normalized_correct=sum(clean),
        )
        print(name, report[name]["correct"], len(rows), flush=True)
    if associative:
        # Feed back actual model outputs into subsequent turns. Never skip a context turn,
        # even if it is marked ineligible for scoring by training replay.
        streams = {"intent": [[q] for q in groups["intent"]], "chain_intent": CHAINS}
        for subset, sequences in streams.items():
            counts = Counter()
            changes = []
            for seq in sequences:
                session = Conversation(system)
                clean_chain = True
                for text, label in seq:
                    out = session.step(text, START)
                    if text in seen:
                        continue
                    matched = out["signal"] == label
                    counts["n"] += 1
                    counts["correct"] += int(matched)
                    if text not in near:
                        counts["normalized_n"] += 1
                        counts["normalized_correct"] += int(matched)
                    if not matched:
                        changes.append(
                            dict(input=text, expected=label, actual=out["signal"], response=out["text"])
                        )
                        clean_chain = False
                counts["chains"] += 1
                counts["no_detected_error"] += int(clean_chain)
            report[subset + "_routed"] = dict(**counts, errors=changes)
            print(subset, "routed", dict(counts), flush=True)
    report["recurrent"] = transitions(system.policy)
    print(report["recurrent"]["full"], flush=True)
    report["dialogues"] = []
    correct = total = 0
    for series in TRACES:
        c = Conversation(system)
        output = []
        for text, target, contains, source in series:
            out = c.step(text, START)
            actual = out["text"]
            ok = out["ended"] and out["style"] == target and (source is None or source == out["source"])
            if target == "quiet":
                ok = ok and not actual
            elif target in ("yes", "no"):
                ok = ok and actual == contains[0]
            else:
                ok = ok and bool(actual) and (not contains or any(s in actual for s in contains))
            if not ok:
                print(text, target, out["style"], out["source"], actual, flush=True)
            output.append(
                dict(
                    query=text,
                    expected=target,
                    source=source,
                    contains=contains,
                    result=out,
                    pass_probe=ok,
                )
            )
            correct += int(ok)
            total += 1
        report["dialogues"].append(output)
    report["passed_turns"] = correct
    report["turns"] = total
    print(correct, total, flush=True)
    (
        ROOT / "results" / ("dialogue_" + version + ("_linked" if associative else "") + ".json")
    ).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", nargs="?", default="n1_perception")
    parser.add_argument("--associative", action="store_true")
    run(**vars(parser.parse_args()))
