"""Frozen evaluation inputs and a local audit of the available training ledgers."""

import argparse
import json
from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
from unicodedata import normalize

from .continual import digest
from .occasion_link import NAMES
from .occasion_verify import NAME as CHECKER
from .reading_replay import norm
from .trace_context_cases import (
    CHRONOLOGY,
    MODES,
    RUNS,
    SEEDS,
    fingerprint,
    repeat,
    repetition_fingerprint,
    streams,
)

ROOT = Path(__file__).resolve().parent
LOCK = {
    "dev": (
        "7cd8010d1294e5b806456005b2fed33da38b48439e48c7e2250f2c4b74e77ba2",
        "e61792780cd5af6598e97ecd8f675d1339da4b6e71fd7b81ac310fde14c4d175",
    ),
    "test": (
        "bc0b86fbc55c3b475c58a32e64799134b11789b87c7475aca57973aefb8e9774",
        "3af1fa914c7b8cfee8d87a9ac5ffed1189ea7254967c0fc4b5900cf913fe60d6",
    ),
}
WEIGHTS = (
    *NAMES.values(),
    CHECKER,
    "n1_refocus_checked",
    "n1_incremental",
    "n1_durability",
    "n1_occasion_aspect",
)
DEPS = (
    "occasion_bank",
    "occasion_habits",
    "occasion_link",
    "occasion_verify",
    "occasion_verify_model",
    "occasion_dialogue",
    "occasion_state",
    "occasion_walk",
    "occasion_hint_index",
    "occasion_hint",
    "occasion_pivot",
    "occasion_model",
    "occasion_aspect",
    "refocus",
    "durability",
    "imprint",
    "native_projection",
    "spoken_probe",
)


def freeze(split):
    observed = fingerprint(split), repetition_fingerprint(split)
    if LOCK[split] != observed:
        raise ValueError("scenario stream changed")
    return {"split": split, "seed": SEEDS[split], "repeats": RUNS[split], "digests": observed}


def provenance(*names):
    files = (
        *DEPS,
        "trace_context_cases",
        "trace_context",
        "trace_context_habits",
        "trace_context_audit",
        *names,
    )
    return {
        "files": {name: digest(ROOT / (name + ".py")) for name in files},
        "checkpoints": {name: digest(ROOT / "adapters" / (name + ".pt")) for name in WEIGHTS},
    }


def output(tag):
    if not tag.isalnum():
        raise ValueError("invalid report name")
    path = ROOT / "results" / ("trace_context_" + tag + ".json")
    if path.exists():
        raise FileExistsError(path)
    return path


def save(path, payload):
    with path.open("x", encoding="utf8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def utterances(split):
    result = {"observations": set(), "queries": set()}
    for _, trial in streams(split):
        result["observations"].update(
            x.text for x in (*trial.history, trial.rival, trial.absent_field)
        )
        result["queries"].update(q.text for q in trial.queries)
    for run in range(RUNS[split]):
        for mode in MODES:
            for swap in (0, 1):
                item = repeat(split, run, mode, swap)
                result["observations"].update(x.text for x in item.history)
                result["queries"].update((item.query, item.recollection))
                for age in CHRONOLOGY:
                    if 0 < age <= 31:
                        time = "昨天" if age == 1 else f"{age}天前"
                        result["queries"].add(item.recollection.replace("今天", time))
    return result


def search(values, key):
    pos = bisect_left(values, key)
    return pos < len(values) and values[pos] == key


def check_ledger(name, scenarios):
    from .neural_dialogue import restore

    ck = restore(name)
    h = sha256()
    if name == CHECKER:
        packed = ck["hashes"].numpy()
        if packed.shape[1] != 32:
            raise ValueError("unexpected ledger width")
        h.update(packed)
        values = packed.view("V32").reshape(-1)

        def lookup(text):
            import numpy as np

            normalized = "".join(c for c in normalize("NFKC", text.lower()) if c.isalnum())
            target = np.void(sha256(normalized.encode()).digest())
            where = int(values.searchsorted(target))
            return bool(where < len(values) and values[where] == target)
    else:
        values = ck["examples"]
        for x in values:
            h.update(x.encode("ascii"))

        def lookup(text):
            return search(values, sha256(norm(text).encode()).hexdigest())

    if h.hexdigest() != ck["meta"]["ledger"]:
        raise ValueError("training ledger changed")
    hits = {key: sum(lookup(s) for s in samples) for key, samples in scenarios.items()}
    return {"intersections": hits, "rows": len(values), "ledger": h.hexdigest()}


def audit(tag):
    path = output(tag)
    fixed = [freeze(split) for split in SEEDS]
    words = {f"{split}_{k}": v for split in SEEDS for k, v in utterances(split).items()}
    inputs = {k: len(v) for k, v in words.items()}
    unique = {
        split: {
            norm(s) for group, samples in words.items() if group.startswith(split) for s in samples
        }
        for split in SEEDS
    }
    overlap = len(unique["dev"] & unique["test"])
    tracked = (NAMES["occasions"], NAMES["occasion_clause"], NAMES["pivot"], CHECKER)
    matches = {}
    for key in tracked:
        matches[key] = check_ledger(key, words)
        print(key, matches[key], flush=True)
    save(
        path,
        {
            "frozen": fixed,
            "provenance": provenance(),
            "distinct_strings": inputs,
            "split_overlap": overlap,
            "ledgers": matches,
            "scope": "Exact normalized text only. Coarse category, refocusing and lifespan models have no comparable raw-sentence ledger. This is not evidence of unseen operators or ordinary human conversation.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    audit(**vars(parser.parse_args()))
