"""Teach the same pair through language, an abbreviated reading, and native writes.

An observation can change the outcome, without the question or the background
changing. Two training views require an account of the result. The third trains
the teacher's free reply, which may differ in wording as well as substance.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from random import Random

from .breadth_course import guided_read
from .breadth_course import schedule as wide
from .cue_course import extras
from .joint_course import Batch, account
from .joint_scenes import canonical, sha
from .listening_course import norm, read_pairs, split
from .listening_teacher import RULES, plan
from .native_encounter import Encounter
from .native_train import encode, example
from .scene_batch import merge

SEED = 517733
CORPUS = 936021
# Concept labels for an auxiliary outcome task, never instructions, templates
# or answer options in a model input.
BRIEF = {
    "replaced": "东西被换掉了。",
    "used": "原来的东西被采用了。",
    "excluded": "没有参与决定。",
    "included": "一起商量后才决定。",
    "stolen": "贡献没被承认。",
    "credited": "贡献得到了认可。",
    "lost": "没有通过。",
    "won": "通过了。",
    "stood_up": "对方失约了。",
    "showed_up": "对方来了。",
    "blamed": "被误会了。",
    "believed": "误会澄清了。",
    "overload": "又加了任务。",
    "shared": "有人分担了。",
    "dismissed": "心事被敷衍了。",
    "heard": "有人认真倾听了。",
    "alone": "被落下了。",
    "invited": "受到了邀请。",
    "setback": "要重头再做。",
    "fixed": "挽救回来了。",
}
QUERIES = (
    "只说结果，我这件事最后怎么样了？",
    "你能用很短的一句话概括结局吗？",
    "先不分析，这次的结果是什么？",
    "概括一下，后来发生了什么？",
    "如果只看最后那一步，发生了什么？",
    "简短说说，我的遭遇是什么？",
    "刚才的事情结果怎样？几个字说就好。",
    "能不能先简短说一下最后的情况？",
)


def partition(pairs, seed=CORPUS):
    """Split before unpacking twins. Exclude collisions of causal evidence.

    Short neutral openings can recur. Track them separately from the changed
    evidence and whole histories. Do not present them as a new vocabulary.
    """
    data = list(pairs)
    if len(data) != len({i for i, _ in data}):
        raise ValueError("duplicate serial")
    reserved = set()
    sig = sha256()
    counts = Counter()
    for i, p in data:
        if len(p) != 8 or not all(norm(t) for t in p):
            raise ValueError("malformed pair")
        sig.update((canonical([i, p]) + "\n").encode())
        fold = split(i, seed)
        counts["eligible" if fold > 1 else "dev" if fold == 1 else "test"] += 1
        if fold < 2:
            reserved.update(map(norm, p[:6]))
    used = set()
    groups = defaultdict(list)
    for i, p in data:
        if split(i, seed) < 2:
            continue
        events = set(map(norm, p[3:5]))
        if len(events) != 2 or events & reserved or norm(p[6]) == norm(p[7]):
            counts["collision"] += 1
            continue
        keys = {(norm(p[1]), norm(p[2]), e) for e in events}
        if used & keys:
            counts["duplicate"] += 1
            continue
        used.update(keys)
        counts["shared_surface"] += int(any(norm(t) in reserved for t in (p[0], p[1], p[2], p[5])))
        a, b, j, *_ = plan(i, seed)
        groups[min(a, b) // 2, j].append((i, p))
    return groups, dict(counts=counts, sha256=sig.hexdigest(), histories=sha(canonical(sorted(used))))


def draw(groups, seed, total):
    """Proportional round-robin across outcome pairs and social requests."""
    if total < 1 or not groups or sum(map(len, groups.values())) < total:
        raise ValueError("too few reviewed pairs")
    rng = Random(seed)
    buckets = [list(groups[k]) for k in sorted(groups)]
    for pool in buckets:
        rng.shuffle(pool)
    order = []
    while len(order) < total:
        rng.shuffle(buckets)
        for pool in buckets:
            if pool:
                order.append(pool.pop())
            if len(order) == total:
                break
    return order


def encounters(i, p, question, seed=CORPUS):
    a, b, _, *_ = plan(i, seed)

    def make(k, arm):
        name = RULES[k][0]
        return Encounter((p[0], p[1], p[2], p[3 + arm]), question, BRIEF[name], name)

    return make(a, 0), make(b, 1)


def language(tok, p):
    from neural.tokenizer import EOS_ID

    from .distill import messages_to_prompt_ids

    rows = []
    for arm in (0, 1):
        e = Encounter((p[0], p[1], p[2], p[3 + arm]), p[5], p[6 + arm], "support")
        messages, reply = example(e)
        q = messages_to_prompt_ids(tok, messages)
        t = tok.encode(reply, allow_special=False) + [EOS_ID]
        rows.append(merge([(q, t)]))
    if max(len(row.tokens) for row in rows) > 640:
        raise ValueError("oversize natural pair")
    # No margin on arbitrary first tokens of unconstrained teacher speech.
    return Batch("support", tuple(rows))


def experience(tok, stop, through, seed, count, links):
    if not 0 < links <= count:
        raise ValueError("write ratio")
    groups, report = partition(read_pairs(24, stop, CORPUS, through))
    draw_order = draw(groups, seed, count)
    out = []
    rng = Random(seed + 3814)
    coverage = Counter()
    for n, (i, p) in enumerate(draw_order):
        out.append(language(tok, p))
        if n >= links:
            continue
        twins = encounters(i, p, rng.choice(QUERIES))
        coverage.update(x.category for x in twins)
        out.append(guided_read(tok, twins))
        out.append(Batch("weights", tuple(encode(tok, x) for x in twins)))
    if set(coverage) != set(BRIEF):
        raise ValueError("missing outcomes")
    return out, dict(
        report,
        start=24,
        stop=stop,
        through=through,
        corpus=CORPUS,
        count=count,
        writes=links,
        coverage=coverage,
        selection=sha(canonical([i for i, p in draw_order])),
    )


def schedule(tok, tag, seed, *, stop, through, language_steps=2350, count=480, links=240):
    prior, meta = wide(tok, tag, seed, visits=238, worlds=160)
    language_batches = [b for b in prior if b.kind == "language"]
    if language_steps < 1 or len(language_batches) < language_steps:
        raise ValueError("language sample")
    rng = Random(seed + 31)
    jobs = [b for b in prior if b.kind != "language"]
    jobs.extend(rng.sample(language_batches, language_steps))
    additional, cues = extras(tok, seed, per_topic=12, write_pairs=5)
    jobs.extend(additional)
    paired, report = experience(tok, stop, through, seed + 113, count, links)
    jobs.extend(paired)
    rng.shuffle(jobs)
    groups = defaultdict(Counter)
    h = sha256()
    for b in jobs:
        groups[b.kind].update(account(b))
        h.update(repr(b).encode())
    return jobs, dict(
        meta,
        steps=len(jobs),
        groups={k: dict(v) for k, v in groups.items()},
        interventions=cues,
        listening=report,
        language_available=dict(meta["groups"]["language"]),
        language_steps=language_steps,
        original_fingerprint=meta["fingerprint"],
        fingerprint=h.hexdigest(),
    )
