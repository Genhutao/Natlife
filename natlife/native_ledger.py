"""Reconstruct the exact paired course for overlap audits, never for fitting."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

from .concept_train import ROOT
from .continual import digest
from .native_train import HOME, SEED, STORE, course, example
from .reading_replay import check_split, load, norm


def material(stories, ordinary, seed):
    r = Random(seed)
    for i, twins in enumerate(stories):
        explicit = r.random() < 0.72
        for side, enc in enumerate(twins):
            messages, answer = example(enc)
            yield dict(
                messages=messages,
                target=answer,
                meta=dict(
                    source="native_pairs",
                    category=enc.category,
                    paired_index=i,
                    side=side,
                    also_explicit=explicit,
                ),
            )
    yield from ordinary


def inspect(rows, held):
    overlap = check_split(held, rows)
    questions = {norm(row["messages"][-1]["content"]) for row in rows}
    overlap["shared_last_user_turn"] = sum(
        norm(row["messages"][-1]["content"]) in questions for row in held
    )
    return overlap


def run():
    tag = "studio192"
    out = HOME / (tag + ".train.jsonl")
    report = ROOT / "results" / ("ledger_" + tag + ".json")
    model = STORE / (tag + ".pt")
    spec = json.loads((ROOT / "results" / ("train_" + tag + ".json")).read_text(encoding="utf8"))
    if spec["tag"] != tag or spec["sha256"] != digest(model) or spec["seed"] != SEED:
        raise ValueError("wrong training artifacts")
    stories, ordinary, desc = course(1392, 1060, SEED)
    if desc != spec["data"]:
        raise ValueError("different curriculum")
    rows = list(material(stories, ordinary, SEED))
    paired = rows[: len(stories) * 2]
    expected = dict(
        weights=len(stories),
        text=sum(x["meta"]["also_explicit"] for x in paired) // 2,
        replay=len(ordinary) // 2,
    )
    if spec["steps"] != expected:
        raise ValueError("step count changed")
    overlaps = {
        s: inspect(rows, load(HOME / (s + ".holdout.jsonl"))) for s in ("studio160", "studio176")
    }
    body = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode()
    info = dict(
        tag=tag,
        source=digest(Path(__file__)),
        sha256=spec["sha256"],
        curriculum=desc["peer_hash"],
        rows=len(rows),
        ledger=sha256(body).hexdigest(),
        steps=expected,
        overlap=overlaps,
        scope="Audit only. Each sibling is recorded once with its events and question. An extra flag counts text replay. A shared final user turn is measured separately from a repeated opening, whole input, or scene.",
    )
    for p, b in ((out, body), (report, (json.dumps(info, indent=2) + "\n").encode())):
        if p.exists():
            if p.read_bytes() != b:
                raise ValueError("different ledger: " + p.name)
        else:
            with p.open("xb") as f:
                f.write(b)
    print(info, flush=True)


if __name__ == "__main__":
    run()
