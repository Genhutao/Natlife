"""Combine an immutable teacher archive with balanced changes of observation."""

import hashlib
from collections import Counter, defaultdict
from random import Random

from .breadth_course import RESERVE_SEED
from .breadth_course import schedule as original
from .cue_dialogues import TOPICS, pair
from .joint_course import Batch, account, contrast_locations
from .joint_scenes import canonical, pairs, sha
from .native_train import encode
from .scene_batch import merge
from .visit_eval import key, suite

TRAIN_SEED = 538642


def interventions(seed, per_topic=36):
    """Exclude held-out visit histories and duplicate observations before encoding."""
    if per_topic < 1:
        raise ValueError("empty intervention set")
    seen = {key(t) for _, group in suite(RESERVE_SEED, 2) for t in group}
    rng = Random(seed + 451)
    for topic in TOPICS:
        found = 0
        for _ in range(per_topic * 20):
            scenario = pair(topic, rng)
            siblings = scenario.episodes()
            keys = {key(t) for t in siblings}
            if len(keys) != 2 or seen & keys:
                continue
            seen.update(keys)
            yield found, scenario
            found += 1
            if found == per_topic:
                break
        if found != per_topic:
            raise ValueError("insufficient unique interventions")


def extras(tok, seed, per_topic, write_pairs):
    if not 0 <= write_pairs <= per_topic:
        raise ValueError("write sampling")
    queue = []
    history_keys = []
    for i, scenario in interventions(seed, per_topic):
        # Neutral replies are context only. Repeatedly teaching "I see" at the
        # intermediate turns would reinforce the student's generic responses.
        dialogues = scenario.text()["dialogues"]
        rows = tuple(merge(list(pairs(tok, turns))[-1:]) for turns in dialogues)
        if max(len(r.tokens) for r in rows) > 640:
            raise ValueError("oversize pair")
        queue.append(Batch("intervention", rows, contrast_locations(rows, (True,))))
        twins = scenario.episodes()
        history_keys.extend(key(t) for t in twins)
        if i < write_pairs:
            queue.append(Batch("links", tuple(encode(tok, t) for t in twins)))
    return queue, dict(
        topics=TOPICS,
        per_topic=per_topic,
        write_pairs_per_topic=write_pairs,
        unique_histories=len(history_keys),
        events_sha256=sha(canonical(sorted(history_keys))),
    )


def schedule(tok, tag, seed=TRAIN_SEED):
    sequence, meta = original(tok, tag, seed, visits=420)
    added, information = extras(tok, seed, per_topic=36, write_pairs=14)
    sequence.extend(added)
    Random(seed + 872).shuffle(sequence)
    stats = defaultdict(Counter)
    signature = hashlib.sha256()
    for b in sequence:
        stats[b.kind].update(account(b))
        signature.update(repr(b).encode())
    return sequence, dict(
        meta,
        steps=len(sequence),
        groups={k: dict(v) for k, v in stats.items()},
        interventions=information,
        original_fingerprint=meta["fingerprint"],
        fingerprint=signature.hexdigest(),
    )
