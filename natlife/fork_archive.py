"""Freeze new, independently reviewed data without touching any older cohort.

The private archive contains dialogue text, the public report only counts
and hashes. One retained pair differs in exactly one past user utterance and
its last reply. No assistant turn in between can carry the changed answer.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from . import studio_forks as forks
from .continual import digest
from .joint_course import archive, prior_sets
from .joint_eval import CHATS
from .joint_scenes import (
    ARCHIVE_END,
    HOME,
    ROOT,
    canonical,
    norm,
    pairs,
    reviewed,
    sha,
    write_once,
)
from .model import load_bytebpe_tokenizer
from .scene_batch import merge
from .studio_train import split_for

SEED = 84715


def key(text):
    return sha(norm(text))


def lessons(db, through, stats):
    """Only fresh reviews. Query text and selected evidence never go to a remote evaluator."""
    query = """select p.uid,p.version,p.family,p.payload,g.payload from accepted p
        join accepted g on g.level=p.uid and g.version='judge1'
        where p.version in ('studio1','studio2') and g.rowid>? and g.rowid<=? and p.rowid<=?
        order by p.uid"""
    for uid, source, family, payload, mark in db.execute(query, (ARCHIVE_END, through, through)):
        stats["new_reviews"] += 1
        chat = reviewed(source, json.loads(payload), mark)
        if not chat:
            stats["review_rejected"] += 1
            continue
        if split_for(chat) != "train":
            stats["older_reservation"] += 1
            continue
        yield dict(uid=uid, family=family, source=source, dialogues=[chat])


def assert_fork(siblings, level):
    n, k = map(int, level.split("."))
    a, b = siblings
    if not (len(a) == len(b) == n and 0 <= k < n - 1):
        raise ValueError("wrong pair length")
    diffs = {
        (i, col)
        for i, (x, y) in enumerate(zip(a, b, strict=True))
        for col in ("u", "a")
        if x[col] != y[col]
    }
    if diffs != {(k, "u"), (n - 1, "a")} or any(
        not norm(a[i][t]) or not norm(b[i][t]) or norm(a[i][t]) == norm(b[i][t]) for i, t in diffs
    ):
        raise ValueError("invalid intervention")
    return k


def paired(db, through, stats):
    marks = forks.receipts(db, SEED, through)
    cross = {
        uid: json.loads(p)
        for uid, p in db.execute(
            "select level,payload from accepted where version='judge_cross2' and seed=? and rowid<=?",
            (SEED, through),
        )
    }
    query = """select uid,family,serial,level,payload from accepted
            where version='fork2' and seed=? and rowid<=? order by uid"""
    for uid, family, serial, level, p in db.execute(query, (SEED, through)):
        stats["structured"] += 1
        task = forks.shared_task(serial, SEED)
        if task.uid != uid or task.level != level or family != task.family:
            raise ValueError("generator changed")
        siblings = json.loads(p)
        k = assert_fork(siblings, level)
        if not forks.agreed(marks, uid, k):
            stats["unconfirmed_both"] += 1
            continue
        # Recompute the answer positions so a damaged match flag cannot pass.
        for side in (0, 1):
            m = marks[f"{uid}.{side}"]
            if m["pick"] != forks.order(uid, side) + 1:
                raise ValueError("blind review position changed")
        v = cross.get(uid)
        if not v or not v["matched"]:
            stats["unconfirmed_cross"] += 1
            continue
        if v["pick"] != forks.cross_order(uid) + 1 or v["reason"] != "ok":
            raise ValueError("cross check changed")
        stats["fully_reviewed"] += 1
        if serial < 72:
            stats["pilot_reserved"] += 1
            continue
        yield dict(uid=uid, family=family, source="fork2", change=k, dialogues=siblings)


def keys(row):
    # Record every opening and the causal intervention for a stricter
    # exclusion than UID-based filtering alone.
    return {key(z[i]["u"]) for z in row["dialogues"] for i in {0, row.get("change", 0)}}


def ending(r):
    return key(r["dialogues"][0][-1]["u"])


def select(rows, blocked, stats):
    """Reserve natural dialogues and both siblings before exposing them to an optimizer."""
    kept = []
    ends = defaultdict(set)
    forbidden = set(blocked)
    for r in rows:
        used = keys(r)
        if used & forbidden or key("") in used:
            stats["prior_or_duplicate"] += 1
            continue
        forbidden.update(used)
        # The same final request must never straddle folds in this new snapshot.
        e = ending(r)
        ends[r["source"] == "fork2", r["family"]].add(e)
        kept.append(r)
    dev = set()
    for group in ends.values():
        order = sorted(group, key=lambda x: sha("history83." + x))
        if len(order) >= 2:
            dev.update(order[: max(1, len(order) // 9)])
    for r in kept:
        r["part"] = "dev" if ending(r) in dev else "train"
    return kept


def summarize(rows):
    folds = defaultdict(Counter)
    kinds = defaultdict(Counter)
    for r in rows:
        f = folds[r["part"]]
        kinds[r["part"]][r["family"]] += 1
        f.update(
            groups=1,
            dialogues=len(r["dialogues"]),
            turns=sum(map(len, r["dialogues"])),
            positions=sum(r["lengths"]),
            max_over_640=sum(n > 640 for n in r["lengths"]),
        )
        if "change" in r:
            f.update(pairs=1, intervening=int(r["change"] + 2 < len(r["dialogues"][0])))
    return dict(folds=folds, families=kinds)


def no_overlap(rows, blocked):
    occupied = set(blocked)
    train = set()
    dev = set()
    for r in rows:
        current = keys(r)
        if current & occupied:
            raise ValueError("reused opening or event")
        occupied.update(current)
        if r["part"] not in ("train", "dev"):
            raise ValueError("invalid split")
        (train if r["part"] == "train" else dev).add(ending(r))
        if len(r["dialogues"]) == 2:
            assert_fork(r["dialogues"], str(len(r["dialogues"][0])) + "." + str(r["change"]))
    if not train or not dev or train & dev:
        raise ValueError("unseparated final requests")


def previous():
    prior, report = archive("initial82")
    blocked, _ = prior_sets(report)
    blocked.update(r["opening"] for r in prior)
    for group in CHATS.values():
        blocked.update(map(key, group))
    return blocked, report


def load(tag):
    if not tag.isalnum():
        raise ValueError("invalid tag")
    path = HOME / (tag + ".breadth.jsonl")
    report = json.loads((ROOT / "results" / ("breadth_" + tag + ".json")).read_text("utf8"))
    if digest(path) != report["sha256"]:
        raise ValueError("breadth data changed")
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    blocked, old = previous()
    if old["scenes"] != report["prior"] or len(rows) != len(set(r["uid"] for r in rows)):
        raise ValueError("archive drift")
    no_overlap(rows, blocked)
    if summarize(rows) != report["stats"]:
        raise ValueError("archive contents")
    return rows, report


def freeze(tag, through, language_only=False):
    if not tag.isalnum() or through <= ARCHIVE_END:
        raise ValueError("invalid data boundary")
    path = HOME / (tag + ".breadth.jsonl")
    target = ROOT / "results" / ("breadth_" + tag + ".json")
    if path.exists() or target.exists():
        raise FileExistsError(tag)
    blocked, report = previous()
    tok = load_bytebpe_tokenizer()
    stats = Counter()
    with closing(
        sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("begin")
        if through > db.execute("select max(rowid) from accepted").fetchone()[0]:
            raise ValueError("boundary not reached")
        pool = list(lessons(db, through, stats))
        if not language_only:
            pool.extend(paired(db, through, stats))
    admitted = []
    for r in pool:
        lengths = [len(merge(list(pairs(tok, dialogue))).tokens) for dialogue in r["dialogues"]]
        if not all(0 < n <= 4096 for n in lengths) or (len(lengths) > 1 and max(lengths) > 640):
            stats["over_budget"] += 1
            continue
        admitted.append(dict(r, lengths=lengths))
    rows = select(admitted, blocked, stats)
    no_overlap(rows, blocked)
    content = "".join(canonical(r) + "\n" for r in rows)
    desc = dict(
        sha256=sha(content),
        through=through,
        prior=report["scenes"],
        language_only=language_only,
        counts=stats,
        stats=summarize(rows),
        code={
            p: digest(ROOT / p)
            for p in ("fork_archive.py", "studio_forks.py", "joint_scenes.py", "joint_eval.py")
        },
        scope="Synthetic reviews only. Normalized starts of older snapshots are blocked. New final prompts are grouped within this split. This does not establish independence of all meanings or correctness of every response.",
    )
    write_once(path, content.encode())
    write_once(target, (json.dumps(desc, indent=2) + "\n").encode())
    print(stats, desc["stats"]["folds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--through", required=True, type=int)
    p.add_argument("--language-only", action="store_true")
    freeze(**vars(p.parse_args()))
