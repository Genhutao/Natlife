"""Train the released 342M Adhara2 in its native chat encoding, without a routing prompt.

Only separately judged, synthetic scenes and constructible, checked worlds are
eligible. Split by conversation before expanding prefixes. Never crop a target
or silently shorten the context to fit a batch.
"""

import argparse
import collections
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path

from .studio_collect import HOME


def split_for(rows):
    # Prefix siblings (including different paraphrases of an answer) stay together.
    s = re.sub(r"[\s。！？，、,.!?]", "", rows[0]["u"].casefold())
    return "holdout" if int(hashlib.sha256(s.encode()).hexdigest()[:8], 16) % 9 == 0 else "train"


def scenes(db, *, max_index, min_index=0):
    sql = """select x.uid,x.version,x.family,x.payload,g.payload from accepted x
       left join accepted g on g.level=x.uid and g.version='judge1'
       where x.version in ('studio1','studio2','long2') and x.serial>=? and x.serial<?
       order by x.serial,x.uid"""
    seen = set()
    for uid, version, kind, raw, grade in db.execute(sql, (min_index, max_index)):
        if uid in seen:
            continue
        seen.add(uid)
        a = json.loads(raw)
        if version.startswith("studio"):
            if grade is None:
                continue
            mark = json.loads(grade)
            if (
                not isinstance(mark, dict)
                or any(type(mark.get(k)) != int for k in ("total", "quality", "keep"))
                or mark["total"] != len(a)
                or not 4 <= mark["quality"] <= 5
                or not 1 <= mark["keep"] <= len(a)
            ):
                continue
            a = a[: mark["keep"]]
        if a:
            yield uid, version, kind, a


def examples(rows, tokenizer, max_tokens=512, max_turns=None):
    from .distill import messages_to_prompt_ids

    history = []
    for j, p in enumerate(rows):
        history.append(dict(role="user", content=p["u"]))
        target = p["a"]
        if max_turns is None or j < max_turns:
            n = (
                len(messages_to_prompt_ids(tokenizer, history))
                + len(tokenizer.encode(target, allow_special=False))
                + 1
            )
            if n <= max_tokens:
                yield dict(messages=list(history), target=target, n=n)
            else:
                break
        history.append(dict(role="assistant", content=target))


def write_snapshot(dest, max_index, max_tokens, seed=9407, min_index=0):
    from .model import load_bytebpe_tokenizer

    tok = load_bytebpe_tokenizer()
    db = sqlite3.connect((HOME / "usage.sqlite3").resolve().as_uri() + "?mode=ro", uri=True, timeout=20)
    try:
        grouped = list(scenes(db, max_index=max_index, min_index=min_index))
    finally:
        db.close()
    random.Random(seed).shuffle(grouped)
    groups = collections.Counter()
    train, dev = [], []
    seen = {}
    conflicts = set()
    for uid, version, kind, turns in grouped:
        split = split_for(turns)
        groups[split] += 1
        for item in examples(turns, tok, max_tokens):
            ident = json.dumps(item["messages"], ensure_ascii=False, sort_keys=True)
            if ident in seen:
                if seen[ident] != item["target"]:
                    conflicts.add(ident)
                continue
            seen[ident] = item["target"]
            item["meta"] = dict(source=version, family=kind, scene=uid)
            (train if split == "train" else dev).append(item)
    info = dict(groups=dict(groups), conflicts=len(conflicts), max_tokens=max_tokens, split_seed=seed)
    for name, items in (("train", train), ("holdout", dev)):
        items[:] = [
            x
            for x in items
            if not conflicts
            or not any(
                json.dumps(x["messages"][:i], ensure_ascii=False, sort_keys=True) in conflicts
                for i in range(1, len(x["messages"]) + 1, 2)
            )
        ]
        result = dict(
            items=len(items),
            multiturn=sum(len(x["messages"]) >= 3 for x in items),
            tokens=sum(x["n"] for x in items),
            families=dict(collections.Counter(x["meta"]["family"] for x in items)),
            longest=max((x["n"] for x in items), default=0),
        )
        content = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in items)
        p = dest.with_suffix("." + name + ".jsonl")
        if p.exists() and p.read_bytes() != content.encode():
            raise ValueError("snapshot already exists")
        p.write_bytes(content.encode())
        info[name] = dict(result, sha256=hashlib.sha256(content.encode()).hexdigest())
    return info


def run(args):
    from .concept_train import ROOT
    from .continual import fit

    if not re.fullmatch("[a-z][a-z0-9_]{1,40}", args.tag):
        raise ValueError("invalid tag")
    dest = HOME / args.tag
    fp = ROOT / "adapters" / (args.tag + ".pt")
    if fp.exists():
        raise ValueError("use a new weight name")
    stats = write_snapshot(dest, args.stop, args.max_tokens, min_index=args.start)
    print("snapshot", stats, flush=True)
    if stats["train"]["items"] < 90 or stats["holdout"]["items"] < 8:
        raise ValueError("need more verified dialogues")
    metrics = fit(
        dest.with_suffix(".train.jsonl").relative_to(ROOT.parent),
        fp.relative_to(ROOT.parent),
        parent=args.parent,
        rank=args.rank,
        epochs=args.epochs,
        threads=args.threads,
        seed=args.seed,
        lr=args.rate,
        batch_size=args.batch,
        checkpoint=True,
    )
    stats["training"] = metrics
    (ROOT / "results" / ("train_" + args.tag + ".json")).write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print("trained", metrics, flush=True)
    from .student_audit import audit

    audit(args.tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--stop", type=int, default=380)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=91734)
    p.add_argument("--parent", type=Path)
    p.add_argument("--rate", type=float, default=0.000064)
    run(p.parse_args())
