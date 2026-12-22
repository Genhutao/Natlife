"""Training-only entry point. Does not construct tests or read their labels."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .continual import digest
from .order_course import corpus, negatives
from .order_fragments import fragments
from .order_reader import SLOTS, Decoder, learn
from .program_actions_run import hashed, snapshot

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "adapters"
FILES = ("order_program.py", "order_course.py", "order_reader.py", "order_fit.py", "order_fragments.py")
MODEL = STORE / "order_reader.pt"


def measure(reader, pairs):
    n = len(pairs)
    scores = Counter()
    groups = Counter()
    good = Counter()
    for (q, y), (p, s, prob) in zip(pairs, reader.read([q for q, _ in pairs]), strict=True):
        groups[y.view] += 1
        good[y.view] += int(y == p)
        scores.update(exact=int(y == p), supported=int(s >= 0.5), both=int(y == p and s >= 0.5), total=1)
        for k, x, t in zip(SLOTS[1:], (*p.tokens(), p.arity), (*y.tokens(), y.arity), strict=True):
            if x == t:
                scores[k] += 1
    assert n == scores["total"]
    return {"scores": dict(scores), "groups": dict(groups), "group_correct": dict(good)}


def info(upstream, rows, other):
    return dict(
        training=upstream["training"],
        n=len(rows),
        negative=len(other),
        fragments=len(fragments()),
        fragment_hash=hashed(fragments()),
        rejected_hash=hashed(other),
        course=hashed([(q, p.tokens()) for q, p in rows]),
        files={p: digest(ROOT / p) for p in FILES},
    )


def fit(name=MODEL):
    if name.exists():
        raise FileExistsError(name)
    _, course, upstream = snapshot()
    noise = negatives(course)
    train, dev = corpus()
    meta = info(upstream, train, noise)
    print("fitting", meta["n"], meta["negative"], flush=True)
    model, log = learn(train, noise, snippets=fragments())
    reader = Decoder(model)
    scores = measure(reader, dev)
    print("held", scores, flush=True)
    report = {"meta": meta, "fit": log, "development": scores}
    assert info(upstream, train, noise) == meta
    with name.open("xb") as f:
        torch.save(dict(report=report, model=model), f)
    print("checkpoint", digest(name), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fit(STORE / "order_pilot.pt" if args.pilot else MODEL)
