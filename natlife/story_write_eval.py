"""Matched probes of natural paired stories, comparing transient writes and full text.

The user-facing question carries neither the outcome code nor the answer
options. Only the diagnostic margin uses a common answer prefix. Free recall
is always decoded from scratch. All detailed synthetic events stay local.
"""

import argparse
import json
from collections import defaultdict
from random import Random
from time import monotonic

import torch

from .batch_decode import client_for
from .continual import digest
from .joint_fit import STORE
from .joint_scenes import ROOT, canonical, sha, write_once
from .listening_course import read_pairs, split
from .native_probe import compare, decode, summarize
from .native_train import encode
from .story_write_course import CORPUS, QUERIES, encounters, partition
from .twin_probe import strict

OUTSIDE = (
    "我先不问你该怎么办，就想听你说清这件事的结局。",
    "刚说的那件事最后是个什么结果？",
    "先讲讲你记得的结果，越短越好。",
    "你还记得我后来怎么样了吗？",
)
TAKE = 1024
THROUGH = 88053


def cohort(sealed, stop=TAKE, through=THROUGH):
    rows = list(read_pairs(24, stop, CORPUS, through))
    _, info = partition(rows)
    data = [(i, r) for i, r in rows if split(i, CORPUS) == (0 if sealed else 1)]
    if not data:
        raise ValueError("empty test stories")
    rng = Random(94136)
    rng.shuffle(data)
    result = []
    for n, (i, r) in enumerate(data):
        familiar = n % 2 == 0
        question = rng.choice(QUERIES if familiar else OUTSIDE)
        result.append((i, "known_query" if familiar else "new_query", encounters(i, r, question)))
    return result, info


def branches(fw, pair, blank):
    model = fw.model
    answers = []
    digests = []
    for t in pair:
        events, q, _ = encode(fw.tokenizer, t)
        # Identical irrelevant cue afterwards, no past tokens in the query.
        for e in events:
            model.memorize_online(e, steps=3, allow_grow=False)
        digests.append(fw.live_digest())
        from .native_train import prompt

        model.memorize_online(prompt(fw.tokenizer, "等一下，我去倒杯水。"), steps=3, allow_grow=False)
        answers.append(decode(fw, q, live=True))
        model.sync_live_memory_from_init()
    if decode(fw, q, live=True) != blank:
        raise ValueError("blank decoding changed after clearing")
    return dict(interruption=answers, distinct=digests[0] != digests[1])


def metrics(rows):
    result = summarize(rows)

    def match(r):
        return [strict(v) == strict(y) for v, y in zip(r["interruption"], r["targets"], strict=True)]

    result.update(
        after_neutral=sum(sum(match(r)) for r in rows),
        after_neutral_both=sum(all(match(r)) for r in rows),
        distinct_states=sum(r["distinct"] for r in rows),
        max_parity=max((x for r in rows for x in r["parity"]), default=None),
    )
    return result


@torch.inference_mode()
def run(name, tag, threads, sealed, eval_stop=TAKE, eval_through=THROUGH,
        witness_stop=None, witness_through=None):
    if not tag.isalnum() or not name.isalnum() or threads < 1:
        raise ValueError("invalid options")
    if not 24 < eval_stop <= CORPUS or eval_through < 1:
        raise ValueError("invalid evaluation cohort")
    out = ROOT / "results" / ("story_write_" + tag + ".json")
    local = STORE / ("story_write_" + tag + ".details.json")
    if out.exists() or local.exists():
        raise FileExistsError(tag)
    data, info = cohort(sealed, eval_stop, eval_through)
    train = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    path = STORE / (name + ".pt")
    if digest(path) != train["sha256"]:
        raise ValueError("adapter changed")
    witness = train["curriculum"].get("listening", {})
    ws = witness.get("stop", TAKE) if witness_stop is None else witness_stop
    wt = witness.get("through", THROUGH) if witness_through is None else witness_through
    archive_ok = True
    if witness:
        if eval_stop > ws or eval_through > wt:
            archive_ok = False
        elif (ws, wt) != (eval_stop, eval_through):
            full = list(read_pairs(24, ws, CORPUS, wt))
            _, archive = partition(full)
            subset = list(read_pairs(24, eval_stop, CORPUS, eval_through))
            by_serial = {i: pair for i, pair in full}
            archive_ok = (
                archive["sha256"] == witness["sha256"]
                and archive["histories"] == witness["histories"]
                and all(by_serial.get(i) == pair for i, pair in subset)
            )
        else:
            archive_ok = (
                info["sha256"] == witness["sha256"]
                and info["histories"] == witness["histories"]
            )
    if not archive_ok:
        raise ValueError("different paired training archive")
    begin = monotonic()
    fw = client_for(str(path), threads=threads).fw
    fw.model.sync_live_memory_from_init()
    initial = fw.live_digest()
    groups = defaultdict(list)
    all_rows = []
    for n, (i, style, pair) in enumerate(data):
        row = compare(fw, pair, parity=n % 8 == 0)
        fw.model.sync_live_memory_from_init()
        row.update(serial=i, style=style, **branches(fw, pair, row["blank"]))
        groups[style].append(row)
        all_rows.append(row)
        if (n + 1) % 12 == 0:
            print(name, n + 1, len(data), round(monotonic() - begin, 1), flush=True)
    if fw.live_digest() != initial or digest(path) != train["sha256"]:
        raise ValueError("residual memory")
    write_once(local, canonical(all_rows).encode())
    result = dict(
        model=name,
        weights=train["sha256"],
        archive=info["sha256"],
        evaluation_cohort=dict(start=24, stop=eval_stop, through=eval_through),
        witness_cohort=dict(start=24, stop=ws, through=wt),
        details=digest(local),
        sealed=sealed,
        threads=threads,
        seconds=round(monotonic() - begin, 2),
        serials=sha(canonical([i for i, _, _ in data])),
        probes=sha(canonical([(r["question"], r["events"], r["targets"]) for r in all_rows])),
        files={
            p: digest(ROOT / (p + ".py"))
            for p in (
                "story_write_course",
                "story_write_eval",
                "native_probe",
                "listening_course",
                "listening_teacher",
            )
        },
        all=metrics(all_rows),
        by_question={k: metrics(v) for k, v in groups.items()},
        scope="Same-provider reviewed synthetic counterfactual events. Strict short outcome vocabulary, not natural reply quality. Full text vs online W1/W2, blank and one neutral write afterwards. No real-time persistence or proof of unrestricted understanding.",
    )
    write_once(out, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(name, result["all"], result["seconds"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("tag")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--sealed", action="store_true")
    p.add_argument("--eval-stop", type=int, default=TAKE)
    p.add_argument("--eval-through", type=int, default=THROUGH)
    p.add_argument("--witness-stop", type=int)
    p.add_argument("--witness-through", type=int)
    run(**vars(p.parse_args()))
