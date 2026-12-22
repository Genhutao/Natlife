"""Read-only replay to check train/evaluation overlap after training.

Only synthetic generators and evaluation sources are replayed here. No weights
are updated. This is a check of complete utterances and task/method pairs,
not a claim that ordinary vocabulary or shorter phrases are disjoint.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random

from .concept_train import ROOT
from .continual import digest
from .outcome_dev import examples
from .outcome_language import decode
from .outcome_observed import spoken
from .outcome_observed_audit import passages, probes
from .outcome_observed_dialogue import SETTINGS, conversation, feedback_examples, transfer
from .outcome_observed_edges import edges
from .outcome_observed_scope import narrated

COURSES = {
    "n1_outcome_observed": ("n1_outcome_indirect", spoken),
    "n1_outcome_observed_scope": ("n1_outcome_observed", narrated),
    "n1_outcome_observed_edges": ("n1_outcome_observed_scope", edges),
}


def heldout():
    for shifted in (False, True):
        for seq, _, _ in passages(shifted):
            for _, text, ev in seq:
                yield text, ev.context, ev.strategy, ev.alternative
    for seq, _, _ in transfer():
        for _, text, ev in seq:
            yield text, ev.context, ev.strategy, ev.alternative
    for generate in (examples, probes):
        for _, row in generate():
            yield row.text, *decode(row.text, row.spans)
    for _, text, _ in feedback_examples():
        yield text, "", "", ""
    for task in SETTINGS:
        for flipped in (False, True):
            for turn in conversation(task, flipped):
                e = turn.event
                yield (
                    (turn.text, e.context, e.strategy, e.alternative)
                    if e
                    else (turn.text, "", "", "")
                )


def replay(name, texts, pairs):
    parent, course = COURSES[name]
    manifest = json.loads(
        (ROOT / "results" / ("train_" + name + ".json")).read_text(encoding="utf8")
    )
    changed = [f for f, expected in manifest["source"].items() if digest(ROOT / f) != expected]
    if changed:
        raise ValueError(("training source changed", changed))
    if digest(ROOT / "adapters" / (parent + ".pt")) != manifest["parent"]:
        raise ValueError(("unexpected parent", name))
    if digest(ROOT / "adapters" / (name + ".pt")) != manifest["sha256"]:
        raise ValueError(("unexpected model", name))
    r = Random(manifest["seed"])
    stream = hashlib.sha256()
    count = Counter()
    count["identical_messages"] = 0
    count["matching_task_and_method"] = 0
    for _ in range(manifest["batch"] * manifest["steps"]):
        row = course(r)
        stream.update(repr((row.text, row.labels())).encode("utf8") + b"\n")
        count["messages"] += 1
        count["identical_messages"] += row.text in texts
        if row.action in ("observe", "compare"):
            context, a, b = decode(row.text, row.spans)
            count["matching_task_and_method"] += (context, a) in pairs or (context, b) in pairs
    return {
        "parent": parent,
        "weights": manifest["sha256"],
        "stream_sha256": stream.hexdigest(),
        "counts": count,
    }


def run(names):
    rows = list(heldout())
    texts = {row[0] for row in rows}
    pairs = {(c, m) for _, c, a, b in rows for m in (a, b) if c and m}
    result = {
        "scope": (
            "Regenerate newly trained streams without invoking the model. Compare full messages and "
            "labeled task-method pairs against the original history and development sets, scope probes "
            "and held-out conversations, transfer and proposal replies. Components of earlier training stages and shorter phrases "
            "can overlap. Counts include repeated training messages."
        ),
        "script": digest(Path(__file__)),
        "evaluation_inputs": len(texts),
        "evaluation_pairs": len(pairs),
        "courses": {name: replay(name, texts, pairs) for name in names},
    }
    print(result, flush=True)
    (ROOT / "results/outcome_observed_replay.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=list(COURSES))
    run(**vars(p.parse_args()))
