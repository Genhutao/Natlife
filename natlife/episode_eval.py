"""Longitudinal tests with simulated calendar dates. The session receives no source text at read time."""

import json
import random
from datetime import date, timedelta

import torch

from .concept_train import ROOT
from .continual import digest
from .episode_train import FOOD, PEERS, question, sentence
from .fast_episode import Diary, load_memory

DAY = date(2026, 5, 30)


def run(name=None):
    torch.set_num_threads(2)
    rng = random.Random(893)
    if name is None:
        m = load_memory()
        factory = Diary
        path = ROOT / "adapters" / "n1_episode.pt"
    else:
        from .trace_memory import Timeline, load_timeline

        m = load_timeline(name)
        factory = Timeline
        path = ROOT / "adapters" / (name + ".pt")
    report = dict(
        encoder=digest(path),
        retention=digest(ROOT / "adapters" / (getattr(m, "retention_name", "n1_retention") + ".pt")),
        seed=893,
        groups={},
        failures=[],
        examples=[],
    )

    def check(group, d, gap, q, target, source, **opts):
        row = d.recall(q, DAY + timedelta(days=gap), **opts)
        expected = dict(token=target, source=source)
        ok = row["token"] == target and row["source"] == source
        stats = report["groups"].setdefault(group, dict(n=0, exact=0, abstained=0, wrong_source=0))
        stats["n"] += 1
        stats["exact"] += int(ok)
        stats["abstained"] += int(row["token"] is None)
        stats["wrong_source"] += int(row["source"] is not None and row["source"] != source)
        if not ok and stats["n"] - stats["exact"] <= 2:
            report["failures"].append(dict(group=group, question=q, expected=expected, observed=row))
        return row

    for i in range(96):
        peer, other = rng.sample(PEERS[-7:], 2)
        meal, wrong, extra = rng.sample(FOOD[-10:], 3)
        slot = i % 3
        old = sentence(rng, slot, other, wrong, test=True).text
        second = sentence(rng, (slot + 1) % 3, other, extra, test=True).text
        prompt = question(rng, slot, 1, "", test=True).text
        older = question(rng, slot, 24, "", test=True).text
        cued = question(rng, slot, 24, peer, test=True).text
        bad = question(rng, slot, 24, other, test=True).text
        for vivid in (False, True):
            event = sentence(rng, slot, peer, meal, vivid, test=True).text
            d = factory(m)
            for line in [old, event, second]:
                d.record(line, DAY)
            if vivid:
                check("vivid24", d, 24, older, meal, 2)
                ablated = factory(m)
                for line in [old, event, second]:
                    ablated.record(line, DAY, no_salience=True)
                check("vivid24_without_salience", ablated, 24, older, meal, 2)
                continue
            now = check("yesterday", d, 1, prompt, meal, 2)
            stale = check("ordinary24", d, 24, older, None, None)
            recovered = check("cued24", d, 24, cued, meal, 2)
            check("cued24_without_cue", d, 24, cued, meal, 2, no_cue=True)
            check("cued24_wrong_person", d, 24, bad, None, None)
            check("ordinary24_without_decay", d, 24, older, meal, 2, no_decay=True)
            if i < 4:
                report["examples"].append(
                    dict(
                        turns=[old, event, second],
                        questions=[prompt, older, cued],
                        predictions=[now, stale, recovered],
                    )
                )
            non_event = sentence(rng, slot, other, extra, noise=True, test=True).text
            d.record(non_event, DAY)
            check("plan_after_correction", d, 1, prompt, meal, 2)
    # 1,024 observed events in 32 successive days. Only the last version of each
    # same-day address counts. Preserve source ids to detect accidental answer reuse.
    d = factory(m)
    expected = {}
    for i in range(1024):
        day = i // 32
        slot = i % 3
        value = rng.choice(FOOD[-10:])
        peer = rng.choice(PEERS[-7:])
        line = sentence(rng, slot, peer, value, vivid=day % 2 == 1, test=True).text
        d.record(line, DAY + timedelta(days=day))
        expected[day, slot] = (value, i + 1, peer)
    for (day, slot), (item, source, peer) in expected.items():
        prompt = question(rng, slot, 31 - day, peer, test=True).text
        check("stream1024", d, 31, prompt, item, source)
    report["state_bytes"] = d.state.weights.numel() * d.state.weights.element_size()
    print(report["groups"])
    filename = "episode_n1.json" if name is None else f"episode_{name}.json"
    (ROOT / "results" / filename).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    with torch.no_grad():
        run(*sys.argv[1:])
