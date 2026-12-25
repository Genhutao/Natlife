"""One language and memory curriculum. Prior and new observations stay disjoint.

The same supervision can reach the text channel, the differentiable write
channel, or both. Gold source IDs never select a line. No retrieved support
or previous answer is added to a weight-only query.
"""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from . import choice_lesson
from .choice_train import read
from .continual import digest
from .distill import messages_to_prompt_ids
from .joint_scenes import HOME, ROOT, norm, pairs, sha
from .native_encounter import Encounter, pair
from .native_train import encode
from .reading_train import UNKNOWN
from .scene_batch import merge


@dataclass(frozen=True)
class Batch:
    kind: str
    inputs: tuple
    contrast: tuple = ()


def archive(tag):
    if not tag.isalnum():
        raise ValueError("invalid archive tag")
    report = json.loads((ROOT / "results" / f"scenes_{tag}.json").read_text("utf8"))
    path = HOME / (tag + ".scenes.jsonl")
    if digest(path) != report["scenes"]:
        raise ValueError("wrong scene archive")
    data = list(read(path))
    if len(data) != report["n"] or len(set(r["uid"] for r in data)) != len(data):
        raise ValueError("missing or repeated scenes")
    left = {r["opening"] for r in data if r["part"] == "train"}
    right = {r["opening"] for r in data if r["part"] == "dev"}
    if not left or not right or left & right:
        raise ValueError("partition leakage")
    return data, report


def visible(r, j, *, increment=False):
    key = "arrivals" if increment else "active"
    return tuple(r["evidence"][str(i)] for i in r["track"][j][key])


def continuity(r, *, blank=None):
    """Only newly recalled evidence enters each user turn, in source order."""
    turns = []
    for j, q in enumerate(r["questions"]):
        lines = visible(r, j, increment=True) if blank is None else ()
        body = "".join(lines)
        turns.append(
            dict(
                u=(body + "\n" if body else "") + q["q"], a=q["expected"] if blank is None else blank[j]
            )
        )
    return turns


def rival_pool(rows):
    pool = defaultdict(set)
    for r in rows:
        if r["part"] != "train" or "questions" not in r:
            continue
        for j, q in enumerate(r["questions"]):
            pool[r["family"], j].add(q["expected"])
    return {k: sorted(v) for k, v in pool.items()}


def twins(r, pool, rng):
    """Intervene on a referenced entity. Both siblings receive one identical query."""
    order = list(range(len(r["questions"])))
    rng.shuffle(order)
    for j in order:
        if not r["track"][j]["complete"]:
            continue
        query = "\n".join(x["q"] for x in r["questions"][: j + 1])
        support = "".join(visible(r, j))
        answer = r["questions"][j]["expected"]
        # One direct mention avoids collisions in longer aliases. Only the
        # supervised branch is edited, never the learned admission policy.
        if answer in query or support.count(answer) != 1:
            continue
        choices = [
            v
            for v in pool.get((r["family"], j), ())
            if v not in support + query and answer not in v and v not in answer and len(v) == len(answer)
        ]
        if not choices:
            continue
        alt = rng.choice(choices)
        result = [
            Encounter((s,), query, a, r["family"])
            for s, a in [(support, answer), (support.replace(answer, alt), alt)]
        ]
        rng.shuffle(result)
        return result
    return None


def prior_sets(report):
    used = set()
    held = set()
    for name, check in report["files"].items():
        path = HOME / name
        if digest(path) != check:
            raise ValueError("prior snapshot changed " + name)
        here = {sha(norm(x["messages"][0]["content"])) for x in read(path)}
        if ".holdout." in name:
            held |= here
        used |= here
    return used, held


def draw_distinct(factory, count, blocked, keys):
    found = 0
    if not count:
        return
    for i in range(count * 50):
        siblings = factory(i)
        starts = set(map(lambda s: sha(norm(s)), keys(siblings)))
        if len(starts) != 2 or starts & blocked:
            continue
        blocked |= starts
        yield siblings
        found += 1
        if found == count:
            return
    raise ValueError("insufficient independent pairs")


def contrast_locations(rows, mask):
    a, b = rows
    if len(mask) != len(a.lengths) or len(a.lengths) != len(b.lengths):
        raise ValueError("mismatched supervision")
    left = right = 0
    out = []
    for needed, u, v in zip(mask, a.lengths, b.lengths, strict=True):
        if needed:
            for off, (x, y) in enumerate(zip(a.targets[left : left + u], b.targets[right : right + v])):
                if x != y:
                    out.append((left + off, len(a.targets) + right + off, x, y))
                    break
            else:
                raise ValueError("identical contrast answers")
        left += u
        right += v
    return tuple(out)


def pack(kind, scenes, rng, positions=480, answers=8):
    """Keep long scenes intact. Bound padding and weigh once per answer in a batch."""
    items = list(scenes)
    rng.shuffle(items)
    items.sort(key=lambda r: len(r.tokens) // 36)
    batch = []
    for row in items:
        if batch and (
            max(len(r.tokens) for r in [*batch, row]) * (len(batch) + 1) > positions
            or sum(len(r.lengths) for r in batch) + len(row.lengths) > answers
        ):
            yield Batch(kind, tuple(batch))
            batch = []
        batch.append(row)
    if batch:
        yield Batch(kind, tuple(batch))


def account(b):
    if b.kind in ("weights", "links"):
        return Counter(
            steps=1,
            answers=len(b.inputs),
            positions=sum(sum(map(len, w)) + len(q) + len(t) - 1 for w, q, t in b.inputs),
            targets=sum(len(t) for _, _, t in b.inputs),
        )
    return Counter(
        steps=1,
        answers=sum(len(r.lengths) for r in b.inputs),
        positions=sum(len(r.tokens) for r in b.inputs),
        targets=sum(len(r.targets) for r in b.inputs),
        contrasts=len(b.contrast),
    )


def schedule(tok, tag, seed, native=312, roles=288, replay=160):
    from neural.tokenizer import EOS_ID

    rng = Random(seed)
    data, report = archive(tag)
    blocked, held = prior_sets(report)
    blocked.update(r["opening"] for r in data)
    held.update(r["opening"] for r in data if r["part"] != "train")
    bank = rival_pool(data)
    sequence = []
    text = defaultdict(list)
    skipped = Counter()

    def row(turns):
        return merge(list(pairs(tok, turns)))

    for r in data:
        if r["part"] != "train":
            continue
        if "dialogue" in r:
            z = row(r["dialogue"])
            if (len(z.tokens), len(z.targets)) != (r["positions"], r["targets"]):
                raise ValueError("encoding drift")
            text["language"].append(z)
            continue
        if not all(x["complete"] for x in r["track"]):
            skipped["insufficient_support"] += 1
            continue
        text["selected"].append(row(continuity(r)))
        if rng.random() < 0.15:
            blank = [rng.choice(UNKNOWN) for _ in r["questions"]]
            text["missing"].append(row(continuity(r, blank=blank)))
        changed = twins(r, bank, rng)
        if changed is None:
            skipped["no_unambiguous_substitution"] += 1
        else:
            sequence.append(Batch("links", tuple(encode(tok, t) for t in changed)))
    for siblings in draw_distinct(
        lambda i: pair(i, seed + 127), native, blocked, lambda group: [t.events[0] for t in group]
    ):
        sequence.append(Batch("weights", tuple(encode(tok, t) for t in siblings)))
    for siblings in draw_distinct(
        lambda i: choice_lesson.pair(i, seed + 253),
        roles,
        blocked,
        lambda group: [t.turns[0][0] for t in group],
    ):
        items = tuple(row(s.rows()) for s in siblings)
        mask = siblings[0].signatures
        sequence.append(Batch("trajectory", items, contrast_locations(items, mask)))
    for name in ("studio144", "studio160", "studio176"):
        examples = [
            x
            for x in read(HOME / (name + ".train.jsonl"))
            if x.get("n", 9999) <= 384
            and sha(norm(x["messages"][0]["content"])) not in held
            and not x["meta"].get("contrast")
        ]
        for x in rng.sample(examples, replay):
            text["replay"].append(
                merge(
                    [
                        (
                            messages_to_prompt_ids(tok, x["messages"]),
                            tok.encode(x["target"], allow_special=False) + [EOS_ID],
                        )
                    ]
                )
            )
    for kind, items in text.items():
        sequence.extend(pack(kind, items, rng))
    rng.shuffle(sequence)
    groups = defaultdict(Counter)
    fingerprint = hashlib.sha256()
    for b in sequence:
        groups[b.kind].update(account(b))
        fingerprint.update(repr(b).encode())
    return sequence, dict(
        archive=tag,
        sha256=report["scenes"],
        steps=len(sequence),
        groups=dict(groups),
        fingerprint=fingerprint.hexdigest(),
        skipped=skipped,
    )
