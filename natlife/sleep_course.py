"""Wake/sleep phasing for Code LoRA consolidation.

New executable tasks are learned in bounded wake bursts. Previous language,
experience and recall batches then replay in a longer sleep burst. The total
steps, examples and inner ordering of each phase are preserved; this module
only changes when consolidation is visited. It does not claim RL dreaming or
automatic self-generated labels.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence


def cycles(new: Sequence[object], replay: Sequence[object], wake: int = 24) -> list[object]:
    """Alternate wake batches with their proportional replay allocation."""
    if type(wake) is not int or wake < 1:
        raise ValueError("wake burst must be positive")
    new, replay = list(new), list(replay)
    if not new:
        return replay
    chunks = [new[i : i + wake] for i in range(0, len(new), wake)]
    if not replay:
        return [item for chunk in chunks for item in chunk]
    out = []
    for i, chunk in enumerate(chunks):
        lo = (len(replay) * i) // len(chunks)
        hi = (len(replay) * (i + 1)) // len(chunks)
        out.extend(chunk)
        out.extend(replay[lo:hi])
    return out


def build(sequence, *, wake=24, seed=417293):
    """Return a deterministic wake/sleep ordering and auditable summary."""
    from .public_code_course import TRAIN_SEED

    # Partitioning and slicing do not mutate batch objects.
    seq = list(sequence)
    new = [b for b in seq if getattr(b, "kind", None) == "code"]
    replay = [b for b in seq if getattr(b, "kind", None) != "code"]
    ordered = cycles(new, replay, wake)
    if len(ordered) != len(seq):
        raise ValueError("wake/sleep lost training batches")
    info = dict(
        order="wake_then_sleep",
        cycles=len(new) // wake + bool(len(new) % wake),
        wake_burst=wake, new_steps=len(new), replay_steps=len(replay),
        seed=int(seed), source_seed=int(TRAIN_SEED),
    )
    # The course seed is already embedded in the shuffled source sequence.
    return ordered, info


def schedule(tok, archive="combined", seed=417293):
    from .public_code_course import schedule as mixed

    sequence, summary = mixed(tok, archive, seed)
    ordered, info = build(sequence, seed=seed)
    digest = hashlib.sha256()
    for batch in ordered:
        digest.update(repr(batch).encode())
    summary = dict(summary)
    summary["mixed_fingerprint"] = summary.get("fingerprint")
    summary["fingerprint"] = digest.hexdigest()
    summary["wake_sleep"] = info
    return ordered, summary
