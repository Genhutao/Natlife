"""Closed-loop tests of changes of direction, independent of natural-language parsing."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .refocus import NAME, Refocus, decide

FAMILIES = (
    "direct",
    "empty_start",
    "similar_start",
    "late",
    "lost",
    "divided",
    "collision",
    "missing_detail",
    "no_answer",
)


def scene(r, family):
    # All channels are anonymous. Locations of relevant rows and cues vary.
    n = r.randint(10, 45)
    c = r.randint(3, 6)
    a, b = r.sample(range(n), 2)
    order = r.sample(range(c), c)
    start, next_cue, last = order[0], order[1], order[-1]
    prior = torch.zeros(c)
    prior[start], prior[next_cue] = 0.96, 0.82
    for j in order[2:]:
        prior[j] = r.uniform(0.17, 0.49)
    codes = torch.tensor([[r.choice([-1.0, 0.0, 1.0]) for _ in range(c)] for _ in range(n)])
    for i in range(n):
        codes[i, r.randrange(c)] = -1
    values = torch.ones(n)
    # Access strength and the context restored by that address are different.
    hit = codes.eq(1)
    codes[a] = 1
    hit[a] = False
    hit[a, next_cue] = True
    wanted = "answer"
    if family == "direct":
        hit[a, start] = True
    elif family == "empty_start":
        hit[:, start] = False
    elif family == "similar_start":
        codes[b] = 1
        codes[b, next_cue] = -1
        hit[b] = codes[b].eq(1)
    elif family == "late":
        hit[a] = False
        hit[a, last] = True
        prior[last] = 0.01
    elif family == "lost":
        hit[a] = False
        wanted = "missing"
    elif family in ("divided", "collision"):
        codes[b] = 1
        hit[b] = False
        hit[b, start] = True
        hit[a, start] = family == "collision"
        wanted = "ambiguous"
    elif family == "missing_detail":
        codes[a, last] = 0
        wanted = "missing"
    elif family == "no_answer":
        values[a] = 0
        wanted = "missing"
    g = torch.Generator().manual_seed(r.randrange(1 << 31))
    sim = codes * (0.9 + 0.1 * torch.rand(n, c, generator=g)) + 0.02 * torch.randn(n, c, generator=g)
    return prior, sim, values, hit, wanted, a


def play(net, data, budget):
    prior, sim, values, hit, wanted, target = data
    tried = torch.zeros_like(prior, dtype=torch.bool)
    visible = torch.zeros_like(values, dtype=torch.bool)
    actions = []
    for _ in range(1 + len(prior)):
        decision = decide(net, torch.ones_like(tried), prior, tried, sim, values, visible)
        if decision.action != "probe":
            break
        if len(actions) >= budget:
            return "budget", False, len(actions)
        j = decision.cue
        if tried[j]:
            raise AssertionError("repeated dead end")
        actions.append(j)
        tried[j] = True
        visible |= hit[:, j]
    action = decision.action
    correct = action == wanted and (wanted != "answer" or decision.row == target)
    return action, correct, len(actions)


def run(seed=175432, each=160, verify=False):
    name = NAME + "_checked" if verify else NAME
    torch.set_num_threads(1)
    net = Refocus.load(name)
    r = Random(seed)
    dst = ROOT / "results" / f"search_{name}_{seed}.json"
    result = {}
    for family in FAMILIES:
        m = Counter()
        for _ in range(each):
            data = scene(r, family)
            first, ok, _ = play(net, data, 1)
            final, correct, steps = play(net, data, 6)
            m["n"] += 1
            m["first"] += int(ok)
            m["complete"] += int(correct)
            m["false_answer"] += int(final == "answer" and not correct)
            m["rescued"] += int(not ok and correct and final == "answer")
            m["extra_probes"] += max(0, steps - 1)
            m["first_" + first] += 1
            m["ended_" + final] += 1
        result[family] = dict(m)
        print(family, dict(m), flush=True)
    report = dict(
        verify=verify,
        seed=seed,
        scope="Abstract cue access only. No language parsing or retrieval of natural words.",
        weights=digest(ROOT / "adapters" / (name + ".pt")),
        audit=digest(Path(__file__)),
        families=result,
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--seed", type=int, default=175432)
    run(**vars(parser.parse_args()))
