"""Matched controls for compression, distraction, relative order and the calendar cutoff."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date, timedelta
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .fact_session import Book
from .reader import load_reader
from .reading_audit import add, record
from .reading_data import revisions
from .timeline import decode
from .trail_data import task


def contains(note, word):
    for v in note.values:
        if len(v) < len(word):
            continue
        try:
            if decode(v[: len(word)].tolist()) == word:
                return True
        except (ValueError, UnicodeDecodeError):
            continue
    return False


def compacted(book):
    cutoff = len(book.notes) - 6
    return replace(
        book, recent=6, notes=tuple(n.compact(8) if i < cutoff else n for i, n in enumerate(book.notes))
    )


def trials(rng, n):
    for i in range(n):
        x = revisions(rng, True) if i % 2 == 0 else task(rng, True, 4)
        background = []
        while len(background) < 80:
            background.extend((task(rng) if rng.random() < 0.5 else revisions(rng)).turns)
        yield x, background[:80]


@torch.inference_mode()
def run(name, seed=144574, n=128):
    torch.set_num_threads(2)
    model = load_reader(name)
    checkpoint = digest(ROOT / "adapters" / f"{name}.pt")
    data = json.loads((ROOT / "results" / f"train_{name}.json").read_text(encoding="utf8"))
    if data["sha256"] != checkpoint:
        raise ValueError("weights changed")
    day = date(2026, 1, 25)
    metrics = defaultdict(Counter)
    for i, (ex, others) in enumerate(trials(Random(seed), n)):
        prefix = "links" if hasattr(ex, "via") else "update"
        link = ()
        if prefix == "links":
            t, l, r = ex.via
            via = ex.turns[t][l:r]
            link = (t + 1,)
        answer, source = "", 0
        if ex.answers:
            t, l, r = ex.answers[0]
            answer, source = ex.turns[t][l:r], t + 1
        clean = add(Book(recent=128), model, ex.turns, day)
        long = add(clean, model, others, day)
        retained = compacted(long)
        # Keep exactly the keys retained for the target but remove the noise.
        short = replace(retained, notes=retained.notes[: len(ex.turns)])
        for label, book in (
            ("clean", clean),
            ("compressed_only", short),
            ("noise_only", long),
            ("both", retained),
        ):
            acc = metrics[prefix + "_" + label]
            res = book.recall(model, ex.question, day + timedelta(days=1))
            record(acc, res, answer, source, link)
            acc["bytes"] += sum(note.size for note in book.notes)
            if source:
                acc["gold_retained"] += int(contains(book.notes[source - 1], answer))
                if link:
                    acc["via_retained"] += int(contains(book.notes[link[0] - 1], via))
            if res.words and res.score() >= 0.7 and (res.words != (answer,) or res.sources != (source,)):
                acc["wrong_sent"] += 1
            if label == "both":
                later = book.recall(model, ex.question, day + timedelta(days=24))
                acc["identical_day_24"] += int(res == later)
                expired = book.recall(model, ex.question, day + timedelta(days=32))
                acc["expired"] += int(not expired.words)
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    report = dict(name=name, sha256=checkpoint, seed=seed, trial_count=n, noise=80, metrics=metrics)
    (ROOT / "results" / f"retention_{name}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    print(
        {
            k: [v["joint"], v["answerable"], v["gold_retained"], v["wrong_sent"]]
            for k, v in metrics.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_reading", "n1_paths", "n1_trails", "n1_anchor","n1_participant","n1_relay","n1_everyday","n1_committee"))
    run(**vars(p.parse_args()))
