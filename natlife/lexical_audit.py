"""Pre-specified comparison of relation weights on two independently composed sets."""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .durability import Durability
from .imprint import Imprint
from .lexical_reader import ALIGNED, PERMUTED, LexicalReader
from .native_projection import ExperienceAdapter
from .path_audit import evaluate
from .path_binder import PATH_NAME, PathBinder
from .spoken_probe import codebook, pair_test, signature, verify


def walk(rows, model, seen):
    total = Counter()
    details = []
    for row in rows:
        stats, detail = evaluate(row, model, seen)
        total.update(stats)
        details.append(detail)
    return dict(total=total, details=details)


def lexical(rows, noise, model, seen):
    reader, basis = model[:2]
    counts = Counter()
    for row in rows:
        counts.update(pair_test(reader, basis, row, seen))
    for text in noise:
        counts["negatives"] += 1
        counts["negative_seen"] += int(signature(text) in seen)
        counts["false_writes"] += int(ExperienceAdapter(reader, basis).observe(text, 1, 1) > 0)
    return counts


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@torch.no_grad()
def run(name):
    from .association_holdout import cases as unseen
    from .path_holdout import cases as previous
    from .spoken_holdout import cases, negatives

    torch.set_num_threads(1)
    dst = ROOT / "results" / f"lexical_audit_{name}.json"
    if dst.exists():
        raise FileExistsError(dst)
    seen, weight = verify(name)
    vocab, tokenizer = codebook()
    net = PathBinder.load() if name == PATH_NAME else LexicalReader.load(name)
    model = (net, vocab, Imprint.load(), Durability.load())
    fresh, diagnostic, single, noise = unseen(), previous(), cases(), negatives()
    report = dict(
        name=name,
        weights=weight,
        tokenizer=tokenizer,
        ledger_size=len(seen),
        data=[fingerprint(z) for z in (fresh, diagnostic, single, noise)],
        files={
            s: digest(ROOT / s)
            for s in (
                "lexical_audit.py",
                "association_holdout.py",
                "path_holdout.py",
                "spoken_holdout.py",
                "path_audit.py",
                "spoken_probe.py",
                "concept_trace.py",
                "native_projection.py",
                "adapters/n1_durability.pt",
                "adapters/n1_incremental.pt",
            )
        },
        scope="Fresh phrasings were not consulted during course design. Diagnostics overlap older tests by design. Always report exact normalized overlap with the fit ledger and keep the same strict path/deletion criteria.",
        fresh=walk(fresh, model, seen),
        diagnostic=walk(diagnostic, model, seen),
        single=lexical(single, noise, model, seen),
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        name,
        dict(report["fresh"]["total"]),
        dict(report["diagnostic"]["total"]),
        dict(report["single"]),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", choices=(PATH_NAME, ALIGNED, PERMUTED), required=True)
    run(**vars(p.parse_args()))
