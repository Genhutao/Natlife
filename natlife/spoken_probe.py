"""Blind binding check. Reports parameter readout, not a language-model pass.

Only the control logic sees the labelled event pair. Each variant gets its own
fresh numeric memory and identical unlabelled question. Readers and checkpoints
are checked separately from the eval data. No questions are answered by a
teacher or a routing table. Negative utterances must not produce any write.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .native_binding import NAME, Binder
from .native_projection import ExperienceAdapter, LexicalProjection
from .reading_replay import norm
from .spoken_holdout import cases, negatives


def signature(text):
    return sha256(norm(text).encode()).hexdigest()


def codebook():
    from fusion.frozen import DEFAULT_SOUL_DIR

    adhara = ROOT.parent / "external" / "Adhara2"
    if str(adhara) not in sys.path:
        sys.path.insert(0, str(adhara))
    from neural.tokenizer import EOS_ID, ByteBPETokenizer

    path = DEFAULT_SOUL_DIR / "tokenizer.json"
    return LexicalProjection(ByteBPETokenizer.load(path), EOS_ID), digest(path)


def address(row):
    category = row["category"]
    key = "where" if category in ("route", "update", "verify") else category
    return key, row["subject"], row["condition"]


def credited(cue, desired, value, *, write):
    return (
        cue.operation == ("write" if write else "read")
        and (cue.field, cue.subject, cue.condition) == desired
        and cue.value == value
    )


def pair_test(reader, basis, row, seen):
    info = Counter(pairs=1, questions_seen=int(signature(row["question"]) in seen))
    key = address(row)
    question = row["question"]
    request = reader.propose(question)
    exact_q = len(request) == 1 and credited(request[0], key, "", write=False)
    info["question_exact"] = int(exact_q)
    hits = []
    for ev, ans in zip(row["events"], row["answers"], strict=True):
        info["events_seen"] += int(signature(ev) in seen)
        memory = ExperienceAdapter(reader, basis)
        exact_s = any(credited(p, key, ans, write=True) for p in reader.propose(ev))
        info["events"] += 1
        info["write_exact"] += int(exact_s)
        info["joint_unfiltered"] += int(exact_s and exact_q)
        memory.observe(ev, 1, 1)
        res = memory.recall(question, 1)
        info["retrieved"] += int(res is not None)
        ok = False
        if res is not None:
            ids = basis(res).argmax(-1).tolist()
            if basis.eos in ids:
                ok = ids[: ids.index(basis.eos)] == basis.ids(ans) and res.sources == (1,)
            info["exact"] += int(ok)
            info["wrong_read"] += int(not ok)
        hits.append(ok and exact_s and exact_q)
        if memory.recall(question, 1, without="all") is not None:
            raise RuntimeError("unexpected projection with no factors")
    info["grounded"] += sum(hits)
    info["both"] = int(all(hits))
    return info


def verify(reader):
    if not reader or not reader.replace("_", "").isalnum():
        raise ValueError("reader")
    p = ROOT / "adapters" / (reader + ".pt")
    source = torch.load(p, map_location="cpu", weights_only=True)
    seen = set(source["examples"])
    if sha256("".join(sorted(seen)).encode()).hexdigest() != source["meta"]["ledger"]:
        raise ValueError("corrupt training ledger")
    for f, s in source["meta"]["sources"].items():
        if digest(ROOT / f) != s:
            raise ValueError("training source changed " + f)
    return seen, digest(p)


@torch.no_grad()
def run(reader=NAME, seed=821795, repeats=3):
    torch.set_num_threads(1)
    seen, weights = verify(reader)
    path = ROOT / "results" / f"spoken_{reader}_{seed}_{repeats}.json"
    if path.exists():
        raise FileExistsError(path)
    data = cases(seed=seed, repeats=repeats)
    noise = negatives()
    sha = sha256(json.dumps([data, noise], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    basis, vocab = codebook()
    net = Binder.load(reader)
    groups = {}
    total = Counter()
    for row in data:
        score = pair_test(net, basis, row, seen)
        total.update(score)
        groups.setdefault(row["category"], Counter()).update(score)
    reject = Counter()
    for text in noise:
        reject["count"] += 1
        reject["seen"] += int(signature(text) in seen)
        mem = ExperienceAdapter(net, basis)
        reject["false_write"] += int(mem.observe(text, 1, 1) > 0)
    result = dict(
        reader=reader,
        weights=weights,
        seed=seed,
        repeats=repeats,
        data=sha,
        vocabulary=vocab,
        files={
            f: digest(ROOT / f)
            for f in (
                "spoken_holdout.py",
                "spoken_probe.py",
                "native_projection.py",
                "native_binding.py",
            )
        },
        scope="Independent phrasings. Numeric lexical projection only. Both requires the actual entity and condition, read and write spans, exact token ids and provenance for both siblings. No chat model, LM logits or teacher. Shared grammars and repeated phrasings reduce independence.",
        total=dict(total),
        negatives=dict(reject),
        by_category=groups,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(reader, dict(total), dict(reject), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reader", default=NAME)
    p.add_argument("--seed", type=int, default=821795)
    p.add_argument("--repeats", type=int, default=3)
    run(**vars(p.parse_args()))
