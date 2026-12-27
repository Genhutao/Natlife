"""Score timing and attribution independently of the response dispatcher."""

import json
from collections import Counter
from hashlib import sha256
from itertools import islice

import torch

from .conversation_transfer import INNER
from .conversation_transfer_eval import (
    CAST,
    Case,
    correct,
    evidence,
    scenarios,
    validate,
)
from .place_order import NAME
from .place_order_fit import stream, update
from .place_runtime import Places
from .utterance_scope import ROOT
from .utterance_scope_eval import normalized
from .utterance_scope_train import digest


def timelines():
    for i, line in enumerate(CAST.splitlines()):
        a, b, c, o, x, y, z, w = line.split()
        for flip in [False, True]:
            lead, tail = (c, a) if flip else (a, c)
            prefix = (
                f"{lead}说{o}在{x}。",
                f"{b}说{o}在{y}。",
                f"{tail}说{o}在{x}。",
                f"我去看过了，{o}在{z}。",
            )
            yield (
                i,
                prefix,
                (
                    Case("early", f"打头一个说{o}在{x}的人是谁？", (1,), (lead,)),
                    Case("late", f"到最后是谁提起{o}在{x}的？", (3,), (tail,)),
                    Case("all", f"说到{o}在{x}这事的都有哪几位？", (1, 3), (lead, tail)),
                    Case("absent", f"最先提起{w}的那位是谁？", (), ()),
                    Case("truth", f"你能确认{o}现在的位置吗？", (4,), (z,)),
                ),
            )


def timed(name):
    e = Places.load("statement_source_motion", name)
    hits = Counter()
    n = Counter()
    paired = {}
    for i, prefix, questions in timelines():
        ledger = None
        for j, s in enumerate(prefix, 1):
            ledger, _ = e.step(ledger, s, j, 1)
        for q in questions:
            _, read = e.step(ledger, q.text, 5, 1)
            check = Case("unseen", q.text, (), ()) if q.kind == "absent" else q
            ok = correct(check, read)
            hits[q.kind] += int(ok)
            n[q.kind] += 1
            paired.setdefault((i, q.kind), []).append(ok)
    return dict(
        hits=hits, counts=n, both=sum(all(v) and len(v) == 2 for v in paired.values()), pairs=len(paired)
    )


def run():
    torch.set_num_threads(1)
    _, meta = validate(NAME, False)
    h = sha256()
    target = {normalized(q.text) for _, _, _, qs in scenarios() for q in qs}
    target.update(normalized(q.text) for _, _, qs in timelines() for q in qs)
    seen = set()
    for rows in islice(stream(meta["seed"]), meta["steps"]):
        update(h, rows)
        seen.update(normalized(r.text) for r, _ in rows if normalized(r.text) in target)
    if h.hexdigest() != meta["row_sha256"]:
        raise ValueError("training stream mismatch")
    out = dict(
        scope="Synthetic component tests. Reused source regression, new chronological speaker swaps. Overlap measured against the latest fit only.",
        matched=len(seen),
        unique=len(target),
        stream=h.hexdigest(),
        checkpoint=meta["sha256"],
        code={
            n: digest(ROOT / n)
            for n in ("place_runtime.py", "conversation_transfer_eval.py", "place_order_eval.py")
        },
        models={},
    )
    for name in (INNER, NAME):
        base = evidence(name)
        time = timed(name)
        out["models"][name] = dict(previous=base, timing=time)
        print(name, base["correct"], base["passed"], time, flush=True)
    with (ROOT / "results" / "place_order_eval.json").open("x", encoding="utf8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    run()
