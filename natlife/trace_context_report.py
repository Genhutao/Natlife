"""Supply auditable source/weight identifiers for the chosen optional language head."""

import json
from hashlib import sha256

from .continual import digest
from .trace_context_audit import ROOT, provenance
from .trace_context_fit import excluded, materials
from .trace_context_reader import NAME


def report(name, *extra):
    files = provenance(
        "trace_context_reader", "trace_context_dialogue", "trace_context_report", *extra
    )
    if not name:
        return files
    if not name.startswith(NAME + "_") or not name[len(NAME) + 1 :].isalnum():
        raise ValueError("invalid reader")
    record = ROOT / "results" / ("train_" + name + ".json")
    info = json.loads(record.read_text(encoding="utf8"))
    if (
        info["checkpoint"] != name + ".pt"
        or info["sha256"] != digest(ROOT / "adapters" / info["checkpoint"])
        or info["sources"] != materials()
        or info["collision"]
    ):
        raise ValueError("changed or contaminated reader")
    files["checkpoints"][name] = info["sha256"]
    files["reader_manifest"] = digest(record)
    return files


def overlap(name):
    from .neural_dialogue import restore

    if not name:
        return None
    report(name)
    source = restore(name)
    mask = source["hashes"].numpy()
    if sha256(mask).hexdigest() != source["meta"]["ledger"] or mask.shape[1] != 32:
        raise ValueError("changed query training ledger")
    heldout = excluded()
    hits = sum(x.tobytes() in heldout for x in mask)
    if hits:
        raise ValueError("held-out input seen")
    return {"training": len(mask), "held_out": len(heldout), "overlap": hits}
