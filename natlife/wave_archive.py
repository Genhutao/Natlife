"""Append independently graded synthetic conversations without reassigning an old holdout.

A wave has a complete serial window and a separately frozen receipt boundary.
Dialogue text is kept in the private archive. Only counts and hashes are shared.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

from .continual import digest
from .fork_archive import (
    ending,
    key,
    keys,
    load,
    no_overlap,
    previous,
    select,
    summarize,
)
from .joint_scenes import HOME, ROOT, canonical, pairs, reviewed, sha, write_once
from .model import load_bytebpe_tokenizer
from .scene_batch import merge
from .studio_train import split_for

CODE = ("wave_archive.py", "fork_archive.py", "joint_scenes.py", "studio_train.py", "scene_batch.py")


def prompts(row):
    return {key(t["u"]) for scene in row["dialogues"] for t in scene}


def additions(db, seed, start, end, through, stats):
    # The versioned UID is the only join key, never textual similarity. Do
    # not infer a good grade from a missing, malformed or subsequent receipt.
    query = """select p.uid,p.family,p.payload,g.payload,p.serial,p.model,g.model
        from accepted p left join accepted g
        on g.version='judge1' and g.level=p.uid and g.rowid<=?
        where p.version='studio2' and p.seed=? and p.serial>=? and p.serial<? and p.rowid<=?
        order by p.serial,p.uid"""
    seen = set()
    for uid, family, payload, mark, index, writer, grader in db.execute(
        query, (through, seed, start, end, through)
    ):
        if index in seen:
            raise ValueError("ambiguous review or generator")
        seen.add(index)
        stats["generated"] += 1
        if not mark:
            stats["ungraded"] += 1
            continue
        if writer != "deepseek-v4.1-flash-1214" or grader != writer:
            raise ValueError("unexpected model")
        stats["reviewed"] += 1
        original = json.loads(payload)
        chat = reviewed("studio2", original, mark)
        if not chat:
            stats["review_rejected"] += 1
            continue
        if split_for(chat) != "train":
            stats["older_reservation"] += 1
            continue
        stats["partial"] += int(len(chat) < len(original))
        yield dict(uid=uid, family=family, source="studio2", dialogues=[chat])
    stats["missing"] = end - start - len(seen)


def history(tags):
    old = {}
    checks = {}
    for tag in tags:
        rows, report = load(tag)
        if tag in checks:
            raise ValueError("duplicate archive")
        checks[tag] = report["sha256"]
        for r in rows:
            if old.setdefault(r["uid"], r) != r:
                raise ValueError("earlier fold or record changed")
    return list(old.values()), checks


def extend(pool, prior, blocked, stats):
    """Retain a deterministic fraction of language plus every causal pair.

    Keep all earlier development records byte equivalent. Fresh user prompts
    colliding with earlier held prompts or endpoints are dropped wholesale.
    """
    if not prior:
        raise ValueError("missing original split")
    taken = set(blocked)
    held = set()
    prior_ends = set()
    old_ids = set()
    replay = []
    for r in prior:
        old_ids.add(r["uid"])
        prior_ends.add(ending(r))
        taken.update(keys(r))
        if r["part"] == "dev":
            held.update(prompts(r))
            replay.append(r)
        elif "change" in r or int(sha("wave.replay." + r["uid"])[:8], 16) % 8 == 0:
            replay.append(r)
    candidates = []
    for r in pool:
        if r["uid"] in old_ids:
            raise ValueError("serial window already trained or reserved")
        if held.intersection(prompts(r)) or ending(r) in prior_ends:
            stats["prior_prompt"] += 1
            continue
        candidates.append(r)
    new = select(candidates, taken, stats)
    # Grouped endpoints are disjoint. Count the distinct user utterances
    # shared across the new folds, including short follow-ups.
    new_keys = {r["uid"] for r in new}
    if not new_keys:
        raise ValueError("no reviewed records")
    cohorts = defaultdict(set)
    for r in new:
        cohorts[r["part"]].update(prompts(r))
    stats["shared_new_utterances"] = len(cohorts["train"] & cohorts["dev"])
    rows = replay + new
    no_overlap(rows, blocked)
    if any(held.intersection(prompts(r)) for r in new):
        raise ValueError("old development exposure")
    return rows, replay, new


def snapshot(tag, prior, seed, start, end, through):
    if (
        not tag.isalnum()
        or min(start, seed) < 0
        or start >= end
        or tag in prior
        or not prior
        or prior[0] != "wide83"
    ):
        raise ValueError("wave specification")
    path = HOME / (tag + ".breadth.jsonl")
    report = ROOT / "results" / ("breadth_" + tag + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(tag)
    old, checks = history(prior)
    blocked, baseline = previous()
    stats = Counter()
    with closing(
        sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("begin")
        if through > db.execute("select max(rowid) from accepted").fetchone()[0]:
            raise ValueError("boundary not reached")
        chats = list(additions(db, seed, start, end, through, stats))
    tok = load_bytebpe_tokenizer()
    pool = []
    for r in chats:
        size = len(merge(list(pairs(tok, r["dialogues"][0]))).tokens)
        if not 0 < size <= 4096:
            stats["over_budget"] += 1
            continue
        pool.append(dict(r, lengths=[size]))
    rows, replay, new = extend(pool, old, blocked, stats)
    payload = "".join(canonical(r) + "\n" for r in rows)
    meta = dict(
        sha256=sha(payload),
        prior=baseline["scenes"],
        parents=checks,
        seed=seed,
        start=start,
        end=end,
        through=through,
        counts=dict(stats),
        stats=summarize(rows),
        retained=summarize(replay),
        new=summarize(new),
        code={k: digest(ROOT / k) for k in CODE},
        scope="New synthetic studio2 records graded by the same teacher in separate requests. No changed earlier splits. Training replays about 1/8 of prior language and all paired histories. Exact prior development prompts are excluded from new records. The open-ended meaning of variants can still overlap.",
    )
    write_once(path, payload.encode())
    write_once(report, (json.dumps(meta, indent=2) + "\n").encode())
    verified, data = load(tag)
    if rows != verified or data != meta:
        raise ValueError("wave reconstruction changed")
    print(meta["counts"], meta["new"]["folds"], meta["stats"]["folds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--prior", nargs="+", default=["wide83"])
    for arg in ("seed", "start", "end", "through"):
        p.add_argument("--" + arg, required=True, type=int)
    snapshot(**vars(p.parse_args()))
