"""Compare frozen N1 readers on natural paragraphs, revisions and intervening turns.

All extracts and paragraphs from CMRC stay local. This is a diagnostic for
bounded copy spans, not a submission to the official CMRC leaderboard.
"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .fact_session import Book
from .fact_train import batch, metrics
from .reader import load_reader
from .reading_data import FILES, corpus, revisions
from .timeline import decode
from .trail_data import task


def count(data, predicted):
    return sum(
        any(w == candidate for candidate in r.answers) for r, w in zip(data, predicted, strict=True)
    )


def natural(model):
    dev, total = corpus("dev")
    train, _ = corpus("train")
    before = {x.row.turns for x in train}
    seen = {x.source for x in train}
    unique = [i for i in dev if i.row.turns not in before and i.source not in seen]
    unique.sort(key=lambda x: len(x.row.turns))
    counts = Counter(full_dev=total, fits_copy_head=len(dev), excluded=len(dev) - len(unique))
    for i in range(0, len(unique), 8):
        group = unique[i : i + 8]
        x, q, d, y, _, _ = batch([i.row for i in group])
        result = model(x, q, d)
        position = result.start[:, 0].argmax(-1)
        claim = result.kind.argmax(-1)
        texts = []
        for j, entry in enumerate(group):
            counts["tested"] += 1
            source, start = divmod(int(position[j]), x.size(-1))
            length = int(result.length[j, 0, position[j]].argmax()) + 1
            tokens = x[j, source, start : start + length].tolist()
            try:
                word = decode(tokens) if len(tokens) == length else ""
            except (UnicodeDecodeError, ValueError):
                word = ""
            single = int(claim[j]) == 2
            confidence = float(
                result.start[j, 0].softmax(-1)[position[j]]
                * result.length[j, 0, position[j]].softmax(-1).max()
            )
            answer = single and word in entry.answers
            hit = source == entry.row.answers[0][0]
            counts["single"] += int(single)
            counts["first_annotated_source"] += int(hit and single)
            counts["exact_with_first_source"] += int(hit and answer)
            accepted = single and confidence >= 0.70 and float(result.kind[j].softmax(-1)[2]) >= 0.70
            counts["accepted"] += int(accepted)
            counts["accepted_exact"] += int(accepted and answer)
            texts.append(word if single else "")
        counts["exact"] += count(group, texts)
    return counts


def record(acc, res, word, at, links):
    claimed = bool(res.words)
    acc["total"] += 1
    if word:
        acc["answerable"] += 1
        correct = res.words == (word,)
        right = res.sources == (at,)
        acc["answer_exact"] += int(correct)
        acc["source"] += int(right)
        acc["joint"] += int(correct and right)
        if links:
            acc["linked"] += 1
            acc["intermediate"] += int(res.bridge in links)
            acc["all_sources"] += int(correct and right and not (set(links) - {res.bridge}))
        accepted = claimed and res.score() >= 0.70
        acc["accepted"] += int(accepted)
        acc["accepted_joint"] += int(accepted and correct and right)
    else:
        acc["lacking"] += 1
        acc["abstained"] += int(not claimed)
        acc["explicit_missing"] += int(res.kind == "missing")
        acc["false_claims"] += int(claimed and res.score() >= 0.70)


def add(book, model, lines, day):
    for line in lines:
        book = book.add(model, line, day, book.notes[-1].turn + 1 if book.notes else 1)
    return book


def recall_test(model, seed):
    # Matched trials. The filler pool never names an experimental participant or object.
    rng = Random(seed)
    day = date(2026, 1, 21)
    groups = defaultdict(Counter)
    stash = []
    for i in range(80):
        item = task(rng, True, 4) if i % 2 else revisions(rng, True)
        if item.answers:
            k, l, r = item.answers[0]
            word, source = item.turns[k][l:r], k + 1
        else:
            word, source = "", 0
        indexes = (item.via[0] + 1,) if hasattr(item, "via") else ()
        category = "trail" if indexes else "revision"
        mem = add(Book(), model, item.turns, day)
        initial = mem
        for noise in (0, 16, 80):
            if noise:
                addenda = []
                while len(addenda) < noise:
                    addenda.extend(task(rng).turns)
                mem = add(initial, model, addenda[:noise], day)
            r = mem.recall(model, item.question, day + timedelta(days=1))
            group = groups[f"{category}_{noise}"]
            record(group, r, word, source, indexes)
            if noise == 80 and i < 6:
                stash.append(
                    dict(kind=category, expected=word, source=source, via=indexes, read=vars(r))
                )
            if noise == 80:
                old = mem.recall(model, item.question, day + timedelta(days=32))
                if old.words:
                    raise AssertionError("expired record")
    return groups, stash


def general(model, seed):
    rng = Random(seed)
    report = {}
    for label, rows in (
        ("same_patterns", [task(rng) for i in range(640)]),
        ("new_patterns", [task(rng, True) for i in range(640)]),
        ("recent", [revisions(rng, True) for i in range(640)]),
        ("many_entities", [task(rng, True, 12) for i in range(240)]),
    ):
        ablations = (
            ("",)
            if label == "same_patterns"
            else ("", "concept", "link", "association", "mix", "focus")
            + (("bridge",) if hasattr(model, "gate_link") else ())
            + (("address",) if hasattr(model,"location") else ())
        )
        for ablate in ablations:
            c = Counter()
            for j in range(0, len(rows), 16):
                subset = rows[j : j + 16]
                c.update(metrics(model, subset, ablate))
            report[label + ("_" + ablate if ablate else "")] = c
        print(label, report[label], flush=True)
    return report


def independent(model):
    from .grounding_probes import PROBES

    subsets = defaultdict(Counter)
    results = []
    day = date(2026, 1, 21)
    for test in PROBES:
        book = add(Book(), model, test.turns, day)
        found = book.recall(model, test.question, day)
        for group in (test.category, "all"):
            record(subsets[group], found, test.answer, test.source, test.via)
        results.append(dict(key=test.key, read=vars(found)))
    return dict(sha256=digest(ROOT / "grounding_probes.py"), counts=subsets, items=results)


@torch.inference_mode()
def run(name, blind=False, seed=917227):
    torch.set_num_threads(2)
    meta = json.loads((ROOT / "results" / f"train_{name}.json").read_text(encoding="utf8"))
    h = digest(ROOT / "adapters" / f"{name}.pt")
    if h != meta["sha256"]:
        raise ValueError("not frozen")
    net = load_reader(name)
    summary = dict(model=name, sha256=h, seed=seed)
    if blind:
        summary.update(independent(net))
        print(summary["counts"], flush=True)
    else:
        summary["general"] = general(net, seed)
        summary["dev_sha256"] = FILES["dev"]
        summary["natural"] = natural(net)
        print(summary["natural"], flush=True)
        summary["noise"], summary["examples"] = recall_test(net, seed + 1)
        print(summary["noise"], flush=True)
    label = "grounding" if blind else "reading"
    (ROOT / "results" / f"{label}_{name}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_cues", "n1_reading", "n1_paths", "n1_trails","n1_anchor","n1_participant","n1_relay","n1_everyday","n1_committee"))
    p.add_argument("--blind", action="store_true")
    run(**vars(p.parse_args()))
