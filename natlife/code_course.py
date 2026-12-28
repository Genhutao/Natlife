"""Mix verified code examples into the existing breadth curriculum without dropping replay."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from .code_archive import STORE, canonical, sha
from .joint_course import account, pack
from .joint_scenes import merge, pairs
from .program_teacher import safe_program

TRAIN_SEED = 417293
REPLAY = "wave107"
RESULTS = Path(__file__).resolve().parents[1] / "natlife" / "results"
MAX_ROW_TOKENS = 3800
CODE_STEP_TARGET = 2048
CODE_KIND = "code"


def load_training(tag: str) -> tuple[list[dict], dict]:
    path = STORE / f"code_training_{tag}.jsonl"
    report = RESULTS / f"code_training_{tag}.json"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    meta = json.loads(report.read_text(encoding="utf8"))
    computed = hashlib.sha256("\n".join(canonical(row) for row in rows).encode()).hexdigest()
    if computed != meta["dataset_sha256"]:
        raise ValueError("code dataset digest")
    if len(rows) != meta["accepted"] or sum(row["meta"]["part"] == "train" for row in rows) != meta["train"]:
        raise ValueError("code split drift")
    if not any(row["meta"]["part"] == "dev" for row in rows):
        raise ValueError("missing development rows")
    return rows, meta


def code_rows(tok, rows: list[dict]) -> tuple[list, list[dict]]:
    fitted, skipped = [], []
    for row in rows:
        if row["meta"].get("part") != "train":
            continue
        messages, target = row["messages"], row["target"]
        if not isinstance(messages, list) or len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("code prompt shape")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("empty code target")
        safe_program(target)
        stream = merge(list(pairs(tok, [{"u": messages[0]["content"], "a": target}])))
        if len(stream.tokens) > MAX_ROW_TOKENS:
            skipped.append({"serial": row["meta"]["serial"], "tokens": len(stream.tokens)})
            continue
        fitted.append(stream)
    if not fitted:
        raise ValueError("no trainable code rows")
    return fitted, skipped


def code_batches(tok, rows: list[dict], seed: int, *, repeat: int | None = None):
    fitted, skipped = code_rows(tok, rows)
    rng = Random(seed ^ 0x51C0DE)
    batches = list(pack(CODE_KIND, fitted, rng, positions=1200, answers=4))
    repeat = min(128, max(4, CODE_STEP_TARGET // max(1, len(batches)))) if repeat is None else repeat
    if not 1 <= repeat <= 128:
        raise ValueError("repeat")
    return batches * repeat, dict(rows=len(fitted), skipped=skipped, batches=len(batches),
                                  repeat=repeat, code_steps=len(batches) * repeat)


def schedule(tok, tag: str, seed: int = TRAIN_SEED):
    from .breadth_course import schedule as replay_schedule

    rows, dataset = load_training(tag)
    batches, info = code_batches(tok, rows, seed)
    replay, replay_info = replay_schedule(tok, REPLAY, seed)
    rng = Random(seed ^ 0x0C0DE)
    sequence = list(replay) + list(batches)
    rng.shuffle(sequence)
    groups = defaultdict(Counter)
    fingerprint = hashlib.sha256()
    for batch in sequence:
        groups[batch.kind].update(account(batch))
        fingerprint.update(repr(batch).encode())
    summary = {
        "archive": tag,
        "dataset_sha256": dataset["dataset_sha256"],
        "code": info,
        "replay": replay_info,
        "steps": len(sequence),
        "groups": {name: dict(counts) for name, counts in groups.items()},
        "fingerprint": fingerprint.hexdigest(),
    }
    return sequence, summary
