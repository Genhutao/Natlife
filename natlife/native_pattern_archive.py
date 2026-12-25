"""Freeze teacher paraphrases after an independent interpretation pass.

The private archive contains no user data. It remains local to avoid shipping
generated text or accidentally merging records obtained after the run began.
"""

import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .native_pattern_narrative import (
    REVIEW,
    TOPICS,
    VERSION,
    accepted_rows,
    form_task,
    review_task,
    spec,
)
from .studio_collect import HOME

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def fingerprint(x):
    return sha256(x.encode("utf8")).hexdigest()


def path(tag):
    if not tag.isalnum():
        raise ValueError("invalid tag")
    return HOME / f"{tag}.patterns.jsonl"


def skeleton(text):
    return re.sub(r"[^\u3400-\u9fff]", "", re.sub("【[人物甲乙]】", "某", text))


def split(rows):
    # Use the same split for lexical variants differing in slot names or punctuation.
    count = Counter()
    variants = defaultdict(set)
    for k, idx, s in rows:
        mode = spec(k)[idx][0]
        mode = "event" if mode in ("positive", "contrast") else mode
        variants[skeleton(s)].add((k if mode != "skip" else -1, mode, s))
    kept = []
    for key, items in sorted(variants.items()):
        if len({(k, m) for k, m, s in items}) > 1:
            count["conflicting"] += 1
            continue
        k, mode, s = min(items)
        fold = "validation" if int(fingerprint(key)[:8], 16) % 8 == 0 else "training"
        kept.append((fold, k, mode, s))
        count[fold] += 1
    return kept, dict(count)


def gather(db, seed, start, end, through):
    queries = db.execute(
        """select a.serial,a.uid,a.payload,b.uid,b.payload,a.family,a.model,b.model
       from accepted a join accepted b on a.seed=b.seed and a.serial=b.serial
       join requests u on u.uid=a.uid and u.status='ok'
       join requests v on v.uid=b.uid and v.status='ok'
       where a.version=? and b.version=? and a.seed=? and a.serial>=? and a.serial<?
       and u.id<=? and v.id<=? order by a.serial""",
        (VERSION, REVIEW, seed, start, end, through, through),
    )
    counts = Counter()
    seen = set()
    models = set()
    rows = []
    for serial, first, x, second, y, f, m1, m2 in queries:
        if serial in seen or m1 != m2:
            raise ValueError("duplicate or mismatched tasks")
        seen.add(serial)
        models.add(m1)
        payload, grades = json.loads(x), json.loads(y)
        if form_task(serial, seed).uid != first or review_task(serial, seed, payload).uid != second:
            raise ValueError("prompt drift")
        k = TOPICS.index(f)
        reviewed = accepted_rows(serial, seed, payload, grades)
        counts["pairs"] += 1
        counts["proposed"] += len(payload)
        counts["agreed"] += len(reviewed)
        rows.extend((k, i, s) for i, s in reviewed)
    if len(models) != 1:
        raise ValueError("expected one teacher")
    samples, unique = split(rows)
    return samples, dict(teacher=next(iter(models)), counts=dict(counts), unique=unique)


def write(tag, seed, start, end, through):
    dest = path(tag)
    report = RESULTS / f"pattern_archive_{tag}.json"
    if dest.exists() or report.exists():
        raise FileExistsError(tag)
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        maxid = db.execute("select max(id) from requests").fetchone()[0]
        if through is None:
            through = maxid
        if not 0 < through <= maxid or not 0 <= start < end:
            raise ValueError("invalid range")
        samples, meta = gather(db, seed, start, end, through)
    finally:
        db.close()
    body = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in samples)
    if not samples:
        raise ValueError("no observations")
    sources = ("native_pattern_archive.py", "native_pattern_teacher.py", "native_pattern_narrative.py")
    stats = dict(
        tag=tag,
        seed=seed,
        start=start,
        end=end,
        through=through,
        sha256=fingerprint(body),
        **meta,
        sources={s: sha256((ROOT / s).read_bytes()).hexdigest() for s in sources},
        counts_by_mode={
            f: dict(Counter(m for fold, k, m, s in samples if fold == f))
            for f in ("training", "validation")
        },
        scope="Synthetic sentences only. Teacher reads a different filling of each paraphrase without seeing the intended labels. Exact agreement is a filter, not independent human verification. Group split by normalized wording, not by held-out semantic category.",
    )
    with dest.open("xb") as out:
        out.write(body.encode("utf8"))
    with report.open("x", encoding="utf8", newline="\n") as out:
        json.dump(stats, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(tag, through, meta, flush=True)


def read(tag):
    p = path(tag)
    meta = json.loads((RESULTS / f"pattern_archive_{tag}.json").read_text("utf8"))
    if sha256(p.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("corrupt corpus")
    buckets = {s: defaultdict(list) for s in ("training", "validation")}
    keys = set()
    for line in p.read_text("utf8").splitlines():
        fold, k, m, text = json.loads(line)
        key = skeleton(text)
        if key in keys:
            raise ValueError("repeated template")
        keys.add(key)
        buckets[fold][(k, m)].append(text)
    return buckets, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--through", type=int)
    p.add_argument("--seed", type=int, default=728135)
    p.add_argument("--start", type=int, default=25)
    p.add_argument("--end", type=int, default=2425)
    write(**vars(p.parse_args()))
