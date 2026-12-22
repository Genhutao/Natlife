"""Blind symbolic address study. No raw transcript is supplied to the retrieval network."""

import argparse
import copy
import json
import random
import statistics
import time
from collections import Counter
from dataclasses import replace

import torch

from .concept_train import ROOT
from .continual import digest
from .cue_archive import fetch
from .durability import Durability
from .experience_state import dump_experience, load_experience
from .growth_language import Reading
from .growth_memory import Experience, Growth, codes
from .imprint import Imprint
from .reactivation import Effort, Reinstater, sources, substantiated


def graph_for(name):
    graph = Growth.load(encoder="n1_sprout_clues", branches=True)
    graph.retention = Durability.load("n1_durability")
    graph.imprint = Imprint.load("n1_incremental")
    graph.reactivation = Reinstater.load(name)
    graph.sparse = True
    return graph


def corpus(graph, seed, n, noise):
    rng = random.Random(seed)
    labels = [
        a + b + c
        for a in "碧白青赤紫金蓝绿"
        for b in "云水河风星山雪月泉叶雨石"
        for c in "灯门柜坛巷街带箫琴楼茶盘扇箱盒桌纸碟桥城池园岭井港湖场柱院馆塔亭庭山墩村绳台"
    ]
    rng.shuffle(labels)
    facts = []
    tests = []
    for i in range(n):
        mode = ("one", "two", "three", "gap", "changed", "reversed", "branch", "semantic")[i % 8]
        root, mid, end = labels.pop(), labels.pop(), labels.pop()
        dest = rng.choice(
            ("书房", "阳台", "食堂", "琴房", "茶室", "后院", "船舱", "水池", "客厅", "卧室")
        )
        other = ("阁楼", "大厅", "厨房")[i % 3]
        group = []

        def add(k, v, rel="located", strength=None):
            group.append(
                Reading(rel, k, v, 1.0, strength if strength is not None else rng.uniform(0.02, 0.28))
            )

        q = "where"
        if mode == "one":
            add(root, dest)
        elif mode == "semantic":
            add(root, dest, "trait")
            q = "property"
        elif mode == "changed":
            add(root, other)
            add(root, dest)
        elif mode == "branch":
            add(root, other, "trait")
            add(root, mid, "container")
            add(mid, dest)
        elif mode == "reversed":
            add(mid, dest)
            add(root, mid, "container")
        elif mode == "gap":
            add(root, mid, "container")
            add(end, dest)
            dest = None
        else:
            add(root, mid, "container")
            if mode == "three":
                add(mid, end, "container")
                add(end, dest)
            else:
                add(mid, dest)
        expected = {"changed": [1], "branch": [1, 2], "reversed": [1, 0]}.get(
            mode, list(range(len(group)))
        )
        # Randomly interleave distractors without breaking correction order.
        ids = []
        for row in group:
            ids.append(len(facts) + 1)
            facts.append(row)
            if rng.random() < 0.25:
                facts.append(
                    Reading("located", labels.pop(), rng.choice(("书房", "大厅", "阳台")), 1.0, 0.16)
                )
        tests.append((mode, codes(root), q, dest, tuple(ids[i] for i in expected)))
    for _ in range(noise):
        facts.append(
            Reading("located", labels.pop(), rng.choice(("食堂", "后院", "阳台", "厨房")), 1.0, 0.12)
        )
    state = Experience()
    for i, row in enumerate(facts, 1):
        state = graph.record(state, row, 100, i)
    return state, tests


def access(graph, state, key, q, age, arm):
    now = 100 + age
    without = "link" if arm == "cut_link" else ""
    plain = graph.query(state, key, q, now, without)
    if arm == "immediate" or plain.settled or plain.guessed:
        return plain, 0
    for step in range(1, 2 if arm == "one_pass" else 5):
        effort = Effort(step, 0.24 if arm == "light" else 1.0)
        p = graph.query(state, key, q, now, without, effort=effort)
        if substantiated(p):
            return p, step
        if p.evidence.bounded or p.evidence.alternatives:
            break
    return plain, 0


def rate(graph, state, tests, age, arm):
    totals = Counter()
    groups = {}
    for mode, key, q, value, expected in tests:
        p, step = access(graph, state, key, q, age, arm)
        correct = bool(value and p.settled and p.value == value and tuple(p.sources) == expected)
        for d in (totals, groups.setdefault(mode, Counter())):
            d["n"] += 1
            if value:
                d["answerable"] += 1
            if p.settled:
                d["right_source_and_value" if correct else "wrong"] += 1
                if value and p.value == value:
                    d["right_value"] += 1
                if step:
                    d[f"recovered_{step}"] += 1
            else:
                d["unknown" if value else "abstained_gap"] += 1
    print(age, arm, dict(totals), flush=True)
    return dict(total=totals, groups=groups)


def measure(graph, state, tests):
    # Repeated reads do not scan, clone, or re-encode the entire archive.
    work = []
    latency = []
    for _, key, q, _, _ in tests:
        live = set()
        arc, complete = fetch(state.archive, (), key, index=state.index, live_positions=live)
        assert complete
        work.append(len(arc) + len(live))
        tic = time.perf_counter()
        graph.query(state, key, q, 107, effort=Effort(4, 1.0))
        latency.append(1000 * (time.perf_counter() - tic))
    return dict(
        stored=len(state.archive) + len(state.recent),
        selected_max=max(work),
        selected_mean=round(statistics.mean(work), 3),
        single_read_median_ms=round(statistics.median(latency), 4),
    )


def assert_identical(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_identical(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b)
        for i, j in zip(a, b, strict=True):
            assert_identical(i, j)
    else:
        assert a == b


def independent_history(graph):
    row = Reading("trait", "月萤", "清甜", 1.0, 0.94)
    m = Experience()
    for i in range(1, 8):
        m = graph.record(m, row, 1, i)
    assert len(m.drafts) == len(m.drafts[0].witnesses) == 1 and not m.bindings
    frozen = copy.deepcopy(dump_experience(m))
    for _ in range(32):
        graph.query(m, codes("月萤"), "property", 8, effort=Effort(4, 1.0))
    assert_identical(dump_experience(m), frozen)
    for day in (3, 6):
        m = graph.record(load_experience(dump_experience(m)), row, day, day + 7)
    assert len(m.bindings) == 1 and not m.drafts
    single = replace(m, archive=(), recent=(), episodic=None, trends=())
    w = single.bindings[0]
    a = graph.query(single, codes("月萤"), "property", 9)
    b = graph.query(single, codes("月萤"), "property", 9, without="binding", effort=Effort(4, 1.0))
    assert a.value == "清甜" and set(sources(a)) == {1, 10, 13} and not b.value
    changed = graph.record(single, replace(row, value="微苦"), 10, 14)
    assert not changed.bindings and len(changed.drafts[0].witnesses) == 1
    assert graph.query(changed, codes("月萤"), "property", 10).value == "微苦"
    return dict(
        same_day_mentions=7,
        read_repetitions=32,
        promoted_on_first_date=False,
        witness_dates=[k.day for k in w.witnesses],
        parameters=w.matrix.numel(),
        read_after_purge=True,
        control_without_weight=False,
        correction_demoted=True,
    )


@torch.inference_mode()
def run(seed, name, n, noise):
    torch.set_num_threads(1)
    graph = graph_for(name)
    state, tests = corpus(graph, seed, n, noise)
    before = copy.deepcopy(dump_experience(state))
    stats = measure(graph, state, tests)
    report = dict(
        seed=seed,
        noise=noise,
        synthetic=True,
        scope="Randomized typed events, symbolic cue supplied. Correct requires answer and ordered primary sources. A missing link requires abstention. No claim about free dialogue.",
        hashes={
            k: digest(ROOT / "adapters" / (k + ".pt"))
            for k in (
                name,
                "n1_conflicts",
                "n1_spread",
                "n1_sprout_clues",
                "n1_incremental",
                "n1_durability",
            )
        },
        retrieval=stats,
        days={},
    )
    for day in (1, 5, 7, 9, 24):
        arms = ["immediate", "deep"]
        if day == 7:
            arms += ["light", "one_pass", "cut_link"]
        report["days"][day] = {arm: rate(graph, state, tests, day, arm) for arm in arms}
    assert_identical(before, dump_experience(state))
    report["no_writes"] = True
    report["consolidation"] = independent_history(graph)
    dest = ROOT / "results" / f"reactivation_{name}_{seed}.json"
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(stats, report["consolidation"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=762831)
    p.add_argument("--name", default="n1_reinstate")
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--noise", type=int, default=1664)
    args = p.parse_args()
    if not args.name.replace("_", "").isalnum() or not 8 <= args.n <= 300 or not 0 <= args.noise <= 2000:
        p.error("invalid study range")
    run(**vars(args))
