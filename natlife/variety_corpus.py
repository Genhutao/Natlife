"""Frozen training-only manifest. Exclude an entire family implicated by the previous audit."""

import json
from collections import defaultdict
from hashlib import sha256

from .concept_train import ROOT
from .program_model import lex


def more_lessons():
    from . import language_lessons, network_lessons, range_lessons
    from .algorithm_verify import corpus

    for name, course in zip(
        ("range", "network", "language"), (range_lessons, network_lessons, language_lessons), strict=True
    ):
        programs, n, fingerprint = corpus(course)
        a = json.loads((ROOT / "results" / f"{name}_corpus.json").read_text(encoding="utf8"))
        t = a["totals"]
        if (
            not programs
            or n != t["questions"]
            or fingerprint != a["stream_sha256"]
            or len(programs) != t["programs"]
            or len(programs) != t["accepted"]
            or not t["passed"]
            or t["examples"] != t["passed"]
            or a["failures"]
        ):
            raise ValueError("unverified " + name)
        yield from course.samples()


def prepare(*, linked=False):
    from .phase_train import preparations

    replay, added, matched, extra = preparations()
    meta = json.loads((ROOT / "results/train_n1_breadth.json").read_text(encoding="utf8"))
    old = [(q, p) for q, p, f in replay[: meta["train"]]]
    if sha256(json.dumps(old, ensure_ascii=False).encode()).hexdigest() != meta["sha256_train"]:
        raise ValueError("wrong ancestor corpus")
    withheld = {p for q, p, f in replay if f == "interval_profit"}
    if not withheld or withheld & {p for q, p in old}:
        raise ValueError("wrong ancestor or exclusion")
    extra.extend(more_lessons())
    if {p for q, p, f in extra} & ({p for q, p, f in replay} | {r.source for r in added}):
        raise ValueError("new stream repeats replay")
    if len({q for q, p, f in extra}) != len(extra):
        raise ValueError("non-unique question")
    replay = [(q, p, f) for q, p, f in replay if p not in withheld]
    if linked:
        # The v1 provenance audit found a second repeated reference in this family.
        excluded = {p for _, p, f in extra if f == "technique_mirror_tail"}
        if len(excluded) != 1 or excluded & {p for _, p, _ in replay}:
            raise ValueError("unverified transfer exclusion")
        extra = [row for row in extra if row[1] not in excluded]
    return replay, added, matched, extra


def equivalent_groups(rows):
    by_source = defaultdict(list)
    for q, p, f in rows:
        by_source[p].append(q)
    groups = [(p, tuple(dict.fromkeys(questions))) for p, questions in by_source.items()]
    return sorted((row for row in groups if len(row[1]) >= 2), key=lambda pair: len(lex(pair[0])))


def paired_batch(groups, rng):
    middle = rng.randrange(len(groups))
    picked = rng.sample(groups[max(0, middle - 20) : middle + 21], 5)
    return [(q, p) for p, questions in picked for q in rng.sample(questions, 2)]
