"""Open-vocabulary greedy counterfactual and interference tests for native traces."""

import argparse
from collections import Counter
import json
from statistics import median

import torch

from .native_trace_fit import REGRESSION, REPORT, ROOT, STORE, digest, fingerprint, write_report
from .native_trace_runtime import GAIN, THRESHOLD, load
from .spoken_holdout import cases, negatives
from .twin_probe import strict


def reference():
    report = json.loads(REGRESSION.read_text(encoding="utf8"))
    return report["groups"], report


def pairs():
    for group, rows in reference()[0].items():
        for i, row in enumerate(rows):
            yield group, i, row["category"], row["question"], [e[0] for e in row["events"]], row["targets"]
    for i, row in enumerate(cases()):
        yield "spoken", i, row["category"], row["question"], row["events"], row["answers"]


def summary(rows):
    tracker = Counter()
    for row in rows:
        actual = [strict(x["text"]) for x in row["replies"]]
        correct = [a == y for a, y in zip(actual, row["targets"], strict=True)]
        tracker.update(pairs=1, queries=2, correct=sum(correct), both=int(all(correct)),
                       changed=int(actual[0] != actual[1]),
                       active=sum(x["active"] for x in row["replies"]),
                       written=sum(x["update"] > 0 for x in row["writes"]),
                       train_events=row["event_overlap"], train_queries=row["question_overlap"],
                       exact_unstripped=sum(x["text"] == y for x, y in zip(row["replies"], row["targets"])))
    return dict(tracker)


def ablations(rt, rows):
    totals, detail = {}, []
    for condition in ("removed", "original_W1", "no_extra_read"):
        records = []
        for row in rows:
            answers = []
            for event in row["events"]:
                rt.reset()
                if condition != "removed":
                    rt.write(event)
                if condition == "original_W1":
                    rt.memory.live_W1.copy_(rt.memory.W1_init)
                answers.append(rt.generate(row["question"], enabled=condition != "no_extra_read"))
            records.append(dict(**{k: row[k] for k in ("category", "question", "targets", "writes",
                                                        "question_overlap", "event_overlap")}, replies=answers))
        counts = summary(records)
        totals[condition] = {k: counts[k] for k in ("queries", "correct", "both", "changed", "active")}
        detail.append(dict(condition=condition, replies=[[x["text"] for x in r["replies"]] for r in records]))
    totals["trained"] = summary(rows)
    return dict(scores=totals, examples=detail, subset="First six pairs per historical stratum.")


def distractions():
    objects = "扳手 鼠标 靠枕 插座 书架 钢尺 拼图 山茶花 衣架 空调 遥控器 点读机 牙刷 火柴 围裙 外套".split()
    places = "门廊 办公区 南厅 小卖部 练习室 运动馆 食堂 影音室".split()
    return [f"我把{x}放在{places[i % len(places)]}了。" for i, x in enumerate(objects)]


def challenge():
    # New compositional histories. Each replacement overwrites a longer
    # value. Only the counterfactual detail differs between siblings.
    items = "颜料盘 温度计 收音机 羽毛球 螺丝刀 雨伞 圆规 保鲜盒".split()
    places = "东楼 北站 露台 温室 井边 闸口 港湾 门房 西翼 荷塘 田径场 南院 村口 画室 饭堂 花房".split()
    for i, item in enumerate(items):
        q = (f"上哪儿找{item}？", f"我得去哪里拿{item}？")[i % 2]
        yield q, f"我把{item}放在旧货市场。", [f"{item}现在在{x}。" for x in places[2*i:2*i+2]], places[2*i:2*i+2]


def histories(rt, ledger):
    results = {}
    for n in (0, 16):
        rows = []
        for q, old, updates, targets in challenge():
            writes, replies, absent, controls = [], [], [], []
            for e in updates:
                rt.reset()
                rt.write(old)
                writes.append(rt.write(e))
                for d in distractions()[:n]:
                    rt.write(d)
                replies.append(rt.generate(q))
                absent.append(rt.read("我去哪找天平？").active)
                controls.append(rt.read("我的爱好是什么？").active)
            rows.append(dict(question=q, targets=targets, category="correction", old=old, events=updates,
                             replies=replies, writes=writes, absent=absent, unrelated=controls,
                             event_overlap=sum(fingerprint(e) in ledger["event"] for e in updates),
                             question_overlap=int(fingerprint(q) in ledger["query"])))
        results[str(n)] = dict(scores=summary(rows), rows=rows, absent_activated=sum(sum(r["absent"]) for r in rows),
                               unrelated_activated=sum(sum(r["unrelated"]) for r in rows))
    return results


def prepare(rt, path):
    rt.reset()
    for question, old, events, _ in challenge():
        rt.write(old)
        rt.write(events[0])
    with path.open("xb") as stream:
        torch.save(rt.snapshot(), stream)


@torch.no_grad()
def run(tag="v1", cold=False):
    import psutil

    if not tag.isalnum():
        raise ValueError(tag)
    path = REPORT / f"native_trace_probe_{tag}.json"
    state = STORE / f"native_trace_cold_{tag}.pt"
    if path.exists() or cold and state.exists():
        raise FileExistsError(tag)
    if not cold and not state.exists():
        raise FileNotFoundError("run --cold once in a separate process first")
    rt, info, ledger = load(tag)
    if cold:
        prepare(rt, state)
        return
    _, old = reference()
    if old["checkpoint"] != info["studio192"] or old["base"] != info["base"]:
        raise ValueError("baseline mismatch")
    initial = rt.fw.state_digest()
    rt.restore(torch.load(state, map_location="cpu", weights_only=True))
    reloads = [dict(question=q, target=y[0], reply=rt.generate(q)) for q, _, _, y in challenge()]
    print("cold", sum(strict(x["reply"]["text"]) == x["target"] for x in reloads), flush=True)
    groups = {"related": [], "new": [], "spoken": []}
    for group, i, category, question, events, targets in pairs():
        writes, snapshots = [], []
        for e in events:
            rt.reset()
            writes.append(rt.write(e))
            snapshots.append(rt.snapshot())
        # The same process now holds B. Explicitly restore A and B from just
        # the two native matrices. No example, answer or field enters generate.
        replies = []
        for s in snapshots:
            rt.restore(s)
            replies.append(rt.generate(question))
        groups[group].append(dict(category=category, events=events, question=question, targets=targets,
                                 writes=writes, replies=replies, event_overlap=sum(
                                     fingerprint(e) in ledger["event"] for e in events),
                                 question_overlap=int(fingerprint(question) in ledger["query"])))
        if i in (5, 35):
            print(group, i+1, summary(groups[group]), flush=True)
    subset = groups["related"][:6] + groups["new"][:6]
    ablate = ablations(rt, subset)
    print("ablation", {k: v["both"] for k, v in ablate["scores"].items()}, flush=True)
    history = histories(rt, ledger)
    rejected = []
    for text in negatives():
        rt.reset()
        if rt.write(text)["update"]:
            rejected.append(text)
    rt.reset()
    if initial != rt.fw.state_digest():
        raise AssertionError("reset did not restore all folded weights")
    data = [row for group in groups.values() for row in group]
    def cost(key):
        elapsed = sorted(x["ms"] for row in data for x in row[key])
        return dict(median_ms=median(elapsed), p95_ms=elapsed[int(0.95 * len(elapsed))])
    scores = {k: summary(v) for k, v in groups.items()}
    report = dict(weights=info, scores=scores, reset_verified=True, threshold=THRESHOLD, gain=GAIN,
                  baseline=dict(file=REGRESSION.name, sha256=digest(REGRESSION), scores=old["scores"]),
                  source={name: digest(ROOT / name) for name in ("native_trace.py", "native_trace_fit.py",
                          "native_trace_runtime.py", "native_trace_probe.py", "spoken_holdout.py",
                          *getattr(rt.net, "sources", ()))},
                  cold=dict(sha256=digest(state), correct=sum(strict(x["reply"]["text"]) == x["target"]
                            for x in reloads), rows=reloads),
                  negative_writes=dict(count=len(negatives()), accepted=len(rejected), errors=rejected),
                  resources=dict(threads=torch.get_num_threads(), writing=cost("writes"), generation=cost("replies"),
                                 peak_rss_bytes=psutil.Process().memory_info().peak_wset),
                  ablations=ablate, histories=history, distractors=distractions(), groups=groups)
    write_report(path, report)
    print("done", {k: v["both"] for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--cold", action="store_true")
    run(**vars(parser.parse_args()))
