"""Controlled history diagnostic for a frozen Adhara adapter.

Only the synthetic generator knows which events are relevant. A compressed
oracle is a ceiling diagnostic, never used at inference or as an evaluator.
"""

import argparse
import json
from collections import Counter

from .batch_decode import chat_many, client_for
from .concept_train import ROOT
from .continual import digest
from .distill import messages_to_prompt_ids
from .synthetic_long import build


def conditions(scene):
    noise = set(scene["noise"])
    return {
        "raw": scene["lines"],
        "oracle": [s for s in scene["lines"] if s not in noise],
        "missing": scene["noise"],
    }


def run(name, count, seed):
    path = ROOT / "adapters" / (name + ".pt")
    sha = digest(path)
    net = client_for(str(path), threads=2)
    tok = net.fw.tokenizer
    limit = net.fw.model.config.max_seq_len
    totals = {k: Counter() for k in ("raw", "oracle", "missing")}
    rows = []
    out = ROOT / "adapters" / f"long_probe_{name}_{seed}.jsonl"
    if out.exists():
        raise FileExistsError(out)
    for i in range(count):
        scene = build(i, seed, include_noise=True)
        histories = {k: [] for k in totals}
        content = conditions(scene)
        for j, q in enumerate(scene["questions"]):
            pool = {}
            details = {}
            for k, c in totals.items():
                c["n"] += 1
                if histories[k] is None:
                    c["overflow"] += 1
                    continue
                text = ("".join(content[k]) + "\n" if not j else "") + q["q"]
                hist = histories[k]
                hist.append(dict(role="user", content=text))
                n = len(messages_to_prompt_ids(tok, hist))
                c["input"] += n
                if n + 32 > limit:
                    histories[k] = None
                    c["overflow"] += 1
                    continue
                pool[k] = hist
            answers = chat_many(net, list(pool.values()), limit=32, batch_size=1) if pool else []
            for k, a in zip(pool, answers, strict=True):
                pool[k].append(dict(role="assistant", content=a))
                ok = bool(q["expected"] in a and not any(s in a for s in q["other"]))
                totals[k]["unopposed_string"] += int(ok)
                totals[k]["exact"] += int(a.strip(" 。？！.,!?\n") == q["expected"])
                details[k] = dict(text=a, hit=ok)
            row = dict(i=i, j=j, kind=scene["kind"], level=scene["level"], answers=details)
            rows.append(row)
            with out.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(i + 1, {k: v["unopposed_string"] for k, v in totals.items()}, flush=True)
    assert digest(path) == sha
    report = dict(
        seed=seed,
        n=count,
        sha256=sha,
        context=limit,
        arms=totals,
        scope="Fresh generated scenes. Greedy three-turn histories. Unopposed strings do not verify semantics. Missing estimates chance matches. Oracle uses ground-truth event selection, not learned retrieval.",
    )
    (ROOT / "results" / (out.stem + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="studio112")
    p.add_argument("--seed", type=int, default=52329)
    p.add_argument("--count", type=int, default=96)
    args = p.parse_args()
    if not args.name.isalnum() or args.count <= 0:
        p.error("bad model or scene count")
    run(**vars(args))
