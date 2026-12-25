"""Recover new, reviewed studio conversations and bounded causal event histories.

Stored training material stays under adapters/studio. Indices and teacher
answers are available to the supervisor only. Admission is query-free.
"""

import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

import torch

from .continual import digest
from .distill import messages_to_prompt_ids
from .event_salience_v2 import CHECKPOINT_V2, EventSelectorV2
from .model import load_bytebpe_tokenizer
from .reading_replay import norm
from .scene_batch import merge
from .scene_capacity import ROOT
from .studio_collect import HOME
from .studio_train import split_for
from .synthetic_long import build, form_task, parse_grounded

ARCHIVE_END = 41473  # Last accepted row in the initial immutable cohort.
SNAPSHOTS = tuple(f"studio{x}" for x in range(64, 193, 16))
MANIFEST = HOME / "joint81.manifest.jsonl"
FINGERPRINT = "41cf5c9a68dd86e8742ad19bada65787920644c29771e4dc85e9732e58dc745b"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def prompt(text):
    return re.sub(r"[\s。！？，、,.!?]", "", text.casefold())


def prior():
    uids = set()
    openings = set()
    stronger = set()
    hashes = {}
    for name in SNAPSHOTS:
        for label in ("train", "holdout"):
            if name == "studio192" and label == "holdout":
                continue
            path = HOME / (name + "." + label + ".jsonl")
            hashes[path.name] = digest(path)
            with path.open(encoding="utf8") as f:
                for line in f:
                    x = json.loads(line)
                    uids.add(x["meta"].get("scene"))
                    s = x["messages"][0]["content"]
                    openings.add(prompt(s))
                    stronger.add(norm(s))
    return uids, openings, stronger, hashes


def reviewed(source, turns, mark):
    if source == "long2":
        return turns
    if source not in ("studio1", "studio2") or not mark:
        return []
    grade = json.loads(mark)
    if not (
        isinstance(grade, dict)
        and all(type(grade.get(k)) is int for k in ("keep", "quality", "total"))
        and grade["total"] == len(turns)
        and 4 <= grade["quality"] <= 5
        and 1 <= grade["keep"] <= len(turns)
    ):
        return []
    return turns[: grade["keep"]]


def pairs(tok, turns):
    from neural.tokenizer import EOS_ID

    history = []
    for x in turns:
        history.append(dict(role="user", content=x["u"]))
        p = messages_to_prompt_ids(tok, history)
        t = tok.encode(x["a"], allow_special=False) + [EOS_ID]
        yield p, t
        history.append(dict(role="assistant", content=x["a"]))


def describe(uid, source, family, turns, tok):
    fitted = list(pairs(tok, turns))
    z = merge(fitted)
    return dict(
        uid=uid,
        source=source,
        family=family,
        turns=len(turns),
        positions=len(z.tokens),
        targets=len(z.targets),
        lengths=[len(p) + len(t) for p, t in fitted],
        content_sha256=sha(canonical(turns)),
        last_question_sha256=sha(turns[-1]["u"]),
        mode="language" if len(z.tokens) < 896 else "cue",
    )


def causal(selector, lines, questions):
    memory = selector.remember(iter(lines))
    keep = set()
    track = []
    past = []
    for question in questions:
        past.append(question)
        now = set(selector.recall(memory, tuple(past)))
        if not now <= set(memory.indices):
            raise ValueError("unobserved source")
        track.append(dict(current=sorted(now), arrivals=sorted(now - keep), active=sorted(now | keep)))
        keep.update(now)
    return list(memory.indices), track


def restore_scene(uid, serial, seed, family, turns, selector):
    t = form_task(serial, seed)
    if uid != t.uid or family != t.family:
        raise ValueError("scene drift")
    if parse_grounded(t, canonical([a["a"] for a in turns])) != turns:
        raise ValueError("unverified synthetic answer")
    s = build(serial, seed)
    qs = s["questions"]
    indices, track = causal(selector, s["lines"], [q["q"] for q in qs])
    # This point is the first comparison to the teacher's source indices.
    for q, z in zip(qs, track, strict=True):
        z["complete"] = set(q["sources"]) <= set(z["active"])
    return dict(
        serial=serial,
        seed=seed,
        seen=len(s["lines"]),
        retained=indices,
        evidence={str(i): s["lines"][i] for i in indices},
        track=track,
        questions=qs,
    )


def candidates(db, tok, selector, old):
    uids, known, strong, _ = old
    seen = set()
    grades = dict(
        db.execute(
            "select level,payload from accepted where version='judge1' and rowid<=?", (ARCHIVE_END,)
        )
    )
    sql = """select uid,version,family,payload,serial,seed from accepted
       where version in ('studio1','studio2','long2') and rowid<=? order by rowid"""
    for uid, source, family, payload, serial, seed in db.execute(sql, (ARCHIVE_END,)):
        if uid in uids:
            continue
        turns = reviewed(source, json.loads(payload), grades.get(uid))
        if not turns or split_for(turns) != "train":
            continue
        initial = turns[0]["u"]
        key = prompt(initial)
        if key in known or key in seen:
            continue
        seen.add(key)
        m = describe(uid, source, family, turns, tok)
        row = dict(
            uid=uid,
            source=source,
            family=family,
            opening=sha(norm(initial)),
            positions=m["positions"],
            targets=m["targets"],
        )
        if source == "long2":
            row.update(restore_scene(uid, serial, seed, family, turns, selector))
        else:
            row["dialogue"] = turns
        if norm(initial) in strong or not norm(initial):
            row["part"] = "excluded"
        yield m, row


def split(rows):
    """Reserve complete episodes. Never split one opening across partitions."""
    groups = defaultdict(set)
    for r in rows:
        if "part" not in r:
            groups[r["source"] == "long2", r["family"]].add(r["opening"])
    reserve = set()
    for openings in groups.values():
        order = sorted(openings, key=lambda s: sha("joint82." + s))
        if len(order) > 1:
            reserve.update(order[: max(1, len(order) // 8)])
    for r in rows:
        r.setdefault("part", "dev" if r["opening"] in reserve else "train")
    return rows


def write_once(path, content):
    with path.open("xb") as f:
        f.write(content)


def prepare(tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dest = HOME / (tag + ".scenes.jsonl")
    report = ROOT / "results" / ("scenes_" + tag + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(2)
    old = prior()
    tok = load_bytebpe_tokenizer()
    selector = EventSelectorV2.load()
    items = []
    with closing(
        sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("begin")
        for i, item in enumerate(candidates(db, tok, selector, old), 1):
            items.append(item)
            if i % 100 == 0:
                print("verified", i, flush=True)
    items.sort(key=lambda p: p[0]["uid"])
    encoded = "".join(canonical(m) + "\n" for m, _ in items)
    if sha(encoded) != FINGERPRINT:
        raise ValueError("candidate snapshot differs " + sha(encoded))
    if not MANIFEST.exists():
        write_once(MANIFEST, encoded.encode())
    if digest(MANIFEST) != FINGERPRINT:
        raise ValueError("manifest changed")
    records = split([r for _, r in items])
    stats = defaultdict(Counter)
    for r in records:
        c = stats[r["part"]]
        if "dialogue" in r:
            c.update(
                language=1, language_turns=len(r["dialogue"]), long_language=int(r["positions"] >= 896)
            )
        else:
            h = r["track"]
            c.update(
                world=1,
                world_turns=len(h),
                observations=r["seen"],
                retained=len(r["retained"]),
                evidence_complete=sum(z["complete"] for z in h),
                end_complete=int(h[-1]["complete"]),
                all_complete=int(all(z["complete"] for z in h)),
                long_world=int(r["positions"] >= 896),
            )
        c.update(full_positions=r["positions"], full_targets=r["targets"])
    content = "".join(canonical(r) + "\n" for r in records).encode()
    meta = dict(
        accepted_through=ARCHIVE_END,
        n=len(records),
        partitions=stats,
        manifest=FINGERPRINT,
        scenes=hashlib.sha256(content).hexdigest(),
        files=old[3],
        selector=digest(CHECKPOINT_V2),
        sources={
            k: digest(ROOT / k)
            for k in (
                "joint_scenes.py",
                "synthetic_long.py",
                "event_salience.py",
                "event_salience_v2.py",
                "scene_batch.py",
            )
        },
        scope="Synthetic data only. Older openings and held-out siblings excluded. Long constructed worlds are re-derived and admitted before questions. Missing sources are recorded. No student answer is scored here.",
    )
    write_once(dest, content)
    write_once(report, (json.dumps(meta, indent=2) + "\n").encode())
    print(dict(stats), meta["scenes"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    prepare(**vars(cli.parse_args()))
