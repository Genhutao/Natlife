"""One shared Adhara curriculum for reviewed language and controlled pasts."""

import hashlib
from collections import Counter, defaultdict
from random import Random

from .fork_archive import load
from .joint_course import (
    Batch,
    account,
    archive,
    continuity,
    contrast_locations,
    pack,
    rival_pool,
    twins,
)
from .joint_scenes import canonical, pairs, sha
from .native_train import encode, example
from .reading_train import UNKNOWN
from .scene_batch import merge
from .visit_course import history
from .visit_eval import key, suite

RESERVE_SEED = 273176
TRAIN_SEED = 486202


def episodes(seed, count):
    held = {key(t) for _, group in suite(RESERVE_SEED, 2) for t in group}
    used = set(held)
    result = []
    for i in range(count * 25):
        group = history(i, seed)
        current = {key(t) for t in group}
        if len(current) != 2 or current & used:
            continue
        used.update(current)
        result.append(group)
        if len(result) == count:
            break
    if len(result) != count:
        raise ValueError("not enough new histories")
    return result, dict(
        count=count, reserved=sha(canonical(sorted(held))), fitted=sha(canonical(sorted(used - held)))
    )


def teach_fork(tok, record):
    # The prefix before the changed observation is identical. Supervise it once.
    left, right = record["dialogues"]
    change = record["change"]
    if (
        left[:change] != right[:change]
        or left[change]["u"] == right[change]["u"]
        or left[change]["a"] != right[change]["a"]
        or left[change + 1 : -1] != right[change + 1 : -1]
        or left[-1]["u"] != right[-1]["u"]
        or left[-1]["a"] == right[-1]["a"]
    ):
        raise ValueError("unexpected contrast")
    a = merge(list(pairs(tok, left)))
    b = merge(list(pairs(tok, right))[change:])
    # First different token, with all preceding reply tokens identical.
    x, y = a.lengths[-1], b.lengths[-1]
    for off, (u, v) in enumerate(zip(a.targets[-x:], b.targets[-y:])):
        if u != v:
            return Batch(
                "fork",
                (a, b),
                ((len(a.targets) - x + off, len(a.targets) + len(b.targets) - y + off, u, v),),
            )
    raise ValueError("indistinguishable answers")


def guided_read(tok, twins):
    """Text reference, using exactly the blank assistant turns of native_probe."""
    from neural.tokenizer import EOS_ID

    from .distill import messages_to_prompt_ids

    records = []
    for t in twins:
        msgs, y = example(t)
        q = messages_to_prompt_ids(tok, msgs)
        records.append(merge([(q, tok.encode(y, allow_special=False) + [EOS_ID])]))
    return Batch("reference", tuple(records), contrast_locations(records, (True,)))


def schedule(tok, tag, seed=TRAIN_SEED, visits=360, worlds=216):
    if min(visits, worlds) < 1:
        raise ValueError("missing causal controls")
    rng = Random(seed)
    rows, report = load(tag)
    prior, old = archive("initial82")
    text = defaultdict(list)
    queue = []
    for r in rows:
        if r["part"] != "train":
            continue
        if "change" in r:
            queue.append(teach_fork(tok, r))
        else:
            row = merge(list(pairs(tok, r["dialogues"][0])))
            if [len(row.tokens)] != r["lengths"]:
                raise ValueError("tokenization drift")
            text["language"].append(row)
    encounters, info = episodes(seed + 12, visits)
    for group in encounters:
        queue.append(Batch("weights", tuple(encode(tok, t) for t in group)))
        queue.append(guided_read(tok, group))
    # Replay complete prior scenes, never the dev split or incomplete answers.
    pool = rival_pool(prior)
    cases = [
        r
        for r in prior
        if r["part"] == "train" and "questions" in r and all(z["complete"] for z in r["track"])
    ]
    for r in rng.sample(cases, worlds):
        text["selected"].append(merge(list(pairs(tok, continuity(r)))))
        changed = twins(r, pool, rng)
        if changed is not None:
            queue.append(Batch("links", tuple(encode(tok, t) for t in changed)))
        if rng.random() < 0.32:
            blank = [rng.choice(UNKNOWN) for _ in r["questions"]]
            text["missing"].append(merge(list(pairs(tok, continuity(r, blank=blank)))))
    for kind, items in text.items():
        queue.extend(pack(kind, items, rng))
    rng.shuffle(queue)
    groups = defaultdict(Counter)
    h = hashlib.sha256()
    for b in queue:
        groups[b.kind].update(account(b))
        h.update(repr(b).encode())
    meta = dict(
        archive=tag,
        sha256=report["sha256"],
        prior=old["scenes"],
        steps=len(queue),
        visits=info,
        groups={k: dict(v) for k, v in groups.items()},
        fingerprint=h.hexdigest(),
    )
    return queue, meta
