"""Mix code4 consensus tasks with the pinned public HumanEval corpus and broad replay."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from . import code_course
from .code_archive import canonical, sha
from .joint_course import account, pack
from .joint_scenes import merge, pairs
from .public_code import safe_program

RESULTS = Path(__file__).resolve().parents[1] / "natlife" / "results"
REPLAY = code_course.REPLAY
TRAIN_SEED = 417293


def archive_tags(archive="combined"):
    """Select the verified private consensus archive while retaining public code."""
    if not isinstance(archive, str) or not archive.replace("_", "").isalnum():
        raise ValueError("invalid code archive tag")
    primary = "code4" if archive in ("combined", "code4") else archive
    return primary, "humaneval", "mbpp"


def _unique_combined(tags=("code4", "humaneval", "mbpp")):
    rows, metas, duplicates, seen = [], [], [], {}
    for tag in tags:
        part, meta = code_course.load_training(tag)
        metas.append(meta)
        for row in part:
            key = canonical(row["messages"][0]["content"])
            meta_key = (tag, row["meta"].get("task_id", row["meta"].get("serial")))
            if key in seen:
                duplicates.append({"kept": seen[key], "dropped": list(meta_key)})
                continue
            seen[key] = list(meta_key)
            rows.append(row)
    return rows, metas, duplicates


def load_combined(tags=("code4", "humaneval", "mbpp")):
    rows, metas, _ = _unique_combined(tags)
    return rows, metas


def public_code_rows(tok, rows):
    fitted, skipped = [], []
    for row in rows:
        if row["meta"].get("part") != "train":
            continue
        messages, target = row["messages"], row["target"]
        if not isinstance(messages, list) or len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("code prompt shape")
        safe_program(target)
        stream = merge(list(pairs(tok, [{"u": messages[0]["content"], "a": target}])))
        if len(stream.tokens) > code_course.MAX_ROW_TOKENS:
            skipped.append({"serial": row["meta"].get("serial", row["meta"].get("task_id")),
                            "tokens": len(stream.tokens)})
            continue
        fitted.append(stream)
    return fitted, skipped


def public_code_batches(tok, rows, seed, *, repeat=None):
    fitted, skipped = public_code_rows(tok, rows)
    if not fitted:
        raise ValueError("no trainable public code rows")
    rng = Random(seed ^ 0x51C0DE)
    batches = list(pack(code_course.CODE_KIND, fitted, rng, positions=1200, answers=4))
    repeat = min(128, max(4, code_course.CODE_STEP_TARGET // max(1, len(batches)))) if repeat is None else repeat
    return batches * repeat, {
        "rows": len(fitted), "skipped": skipped, "batches": len(batches), "repeat": repeat,
        "code_steps": len(batches) * repeat,
    }


def schedule(tok, archive: str = "combined", seed: int = TRAIN_SEED, *, tags=None):
    tags = archive_tags(archive) if tags is None else tags
    rows, metas, duplicates = _unique_combined(tags)
    batches, info = public_code_batches(tok, rows, seed)
    from .breadth_course import schedule as replay_schedule

    replay, replay_info = replay_schedule(tok, REPLAY, seed)
    rng = Random(seed ^ 0x0C0DE)
    sequence = list(replay) + list(batches)
    rng.shuffle(sequence)
    groups = {}
    for kind in sorted({batch.kind for batch in sequence}):
        total = Counter()
        for batch in sequence:
            if batch.kind == kind:
                total.update(account(batch))
        groups[kind] = dict(total)
    fingerprint = hashlib.sha256()
    for batch in sequence:
        fingerprint.update(repr(batch).encode())
    summary = {
        "archives": list(tags),
        "sources": [m["dataset_sha256"] for m in metas],
        "duplicates": duplicates,
        "code": info,
        "replay": replay_info,
        "steps": len(sequence),
        "groups": groups,
        "fingerprint": fingerprint.hexdigest(),
    }
    return sequence, summary
