"""Repeated-evidence probes on real, temporary Adhara W1/W2 updates."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict

import torch

from .batch_decode import client_for
from .continual import digest
from .joint_fit import STORE
from .joint_scenes import ROOT, canonical, sha, write_once
from .native_probe import compare, decode, summarize
from .native_train import encode
from .twin_probe import strict
from .visit_course import TOPICS, UNCERTAIN, history


def key(t):
    return sha(canonical(t.events))


def controls(fw, twins):
    """Query the first event alone and compare to the neutral shared tail."""
    first = []
    model = fw.model
    for t in twins:
        events, question, _ = encode(fw.tokenizer, t)
        model.sync_live_memory_from_init()
        model.memorize_online(events[0], steps=3, allow_grow=False)
        first.append(decode(fw, question, live=True))
    model.sync_live_memory_from_init()
    model.memorize_online(events[-1], steps=3, allow_grow=False)
    last = decode(fw, question, live=True)
    model.sync_live_memory_from_init()
    return dict(first=first, last=last, cleared=decode(fw, question, live=True))


def score(rows):
    stats = summarize(rows)
    stats.update(
        first_abstain=sum(strict(v) == strict(UNCERTAIN) for r in rows for v in r["first"]),
        first_same_as_full=sum(
            strict(a) == strict(b) for r in rows for a, b in zip(r["first"], r["written"], strict=True)
        ),
        last_abstain=sum(strict(r["last"]) == strict(UNCERTAIN) for r in rows),
        resets_equal=sum(r["cleared"] == r["blank"] for r in rows),
        max_parity=max((v for r in rows for v in r["parity"]), default=None),
    )
    return stats


def suite(seed, n):
    return [
        (style, history(i, seed, novel=novel))
        for style, novel in (("familiar", False), ("novel", True))
        for i in range(3 * len(TOPICS) * n)
    ]


@torch.inference_mode()
def run(name, tag, threads, seed, n):
    if not name.isalnum() or not tag.isalnum() or min(threads, n) <= 0:
        raise ValueError("invalid evaluation")
    out = ROOT / "results" / ("visits_" + tag + ".json")
    local = STORE / ("visits_" + tag + ".details.json")
    if out.exists() or local.exists():
        raise FileExistsError(tag)
    path = STORE / (name + ".pt")
    train = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(path) != train["sha256"]:
        raise ValueError("changed weights")
    episodes = suite(seed, n)
    seen = {key(t) for _, twins in episodes for t in twins}
    if len(seen) != 2 * len(episodes):
        raise ValueError("duplicate histories")
    saved = train.get("curriculum", {}).get("visits", {})
    if saved:
        fingerprint = sha(canonical(sorted(seen)))
        if fingerprint != saved["reserved"]:
            raise ValueError("different reservation")
    fw = client_for(str(path), threads=threads).fw
    fw.model.sync_live_memory_from_init()
    start = fw.live_digest()
    data = []
    groups = defaultdict(list)
    for i, (style, twins) in enumerate(episodes):
        sample = compare(fw, twins, parity=(i % len(TOPICS) == 0))
        control = controls(fw, twins)
        if sample["blank"] != control["cleared"]:
            raise ValueError("reset did not reproduce blank generation")
        row = dict(style=style, **sample, **control)
        data.append(row)
        groups[style].append(row)
        groups[sample["category"].split("_")[0]].append(row)
        if (i + 1) % 15 == 0:
            print(i + 1, "of", len(episodes), score(data)["written_both"], flush=True)
    if fw.live_digest() != start or digest(path) != train["sha256"]:
        raise ValueError("residual state")
    write_once(local, canonical(data).encode())
    result = dict(
        model=name,
        sha256=train["sha256"],
        seed=seed,
        cycles=n,
        threads=threads,
        probes=sha(canonical([(s, [asdict(e) for e in p]) for s, p in episodes])),
        sources={p: digest(ROOT / p) for p in ("visit_course.py", "visit_eval.py", "native_probe.py")},
        details=digest(local),
        all=score(data),
        groups={k: score(rows) for k, rows in groups.items()},
        scope="Four independent text observations per synthetic calendar. W1/W2 updated online. Same final event and question on both sides. Strict abstention uses one exact phrase. This does not exercise wall-time consolidation or prove long-term human memory.",
    )
    write_once(out, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print("done", result["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--n", type=int, default=2)
    p.add_argument("--seed", type=int, default=273176)
    run(**vars(p.parse_args()))
