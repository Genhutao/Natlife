"""Counterfactual tests of multi-source retrieval from new parameter states.

Derive the question path without inspecting the recorded episode. Score its
predictions only after a complete retrieval. Delete evidence by replaying all
other observations in a fresh state; source ids are never features.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_trace import ConceptTrace
from .concept_train import ROOT
from .continual import digest
from .durability import Durability
from .imprint import Imprint
from .path_binder import PATH_NAME, PathBinder
from .spoken_probe import codebook, signature, verify


def surfaces(basis, result):
    if result is None:
        return None
    ids = basis(result.result).argmax(-1).tolist()
    if basis.eos not in ids:
        return None
    return ids[: ids.index(basis.eos)]


def matches(answer, result, basis):
    return surfaces(basis, result) == basis.ids(answer)


def path_correct(net, row):
    proposal = net.interpret(row["question"])
    if proposal is None or len(proposal.cues) != 1:
        return False
    p = proposal.cues[0]
    return (
        p.operation == "read"
        and (p.field, *proposal.following) == tuple(row["fields"])
        and p.subject == row["subject"]
        and p.condition == row["condition"]
    )


def evaluate(row, model, seen):
    encoder, basis, update, retention = model
    question = row["question"]
    ok = path_correct(encoder, row)
    tally = Counter(pairs=1, plan_exact=int(ok), question_seen=int(signature(question) in seen))
    both = True
    outcomes = []

    def replay(events, skip=0):
        mem = ConceptTrace(encoder, basis, update, retention)
        for n, msg in enumerate(events, 1):
            if n != skip:
                mem.observe(msg, 1, n)
        return mem

    for world in row["worlds"]:
        events = world["events"]
        mem = replay(events)
        value = mem.recall(question, 1)
        carry = mem.recall(question, 1, without="carry")
        if mem.recall(question, 1, without="all") is not None:
            raise ValueError("nonempty ablation")
        tally["items"] += 1
        tally["read"] += int(value is not None)
        tally["used_events"] += len(events)
        tally["events_seen"] += sum(signature(s) in seen for s in events)
        tally["dynamic_parameters"] += mem.dynamic_parameters
        target = world["answer"]
        raw = matches(target, value, basis)
        refs = tuple(world["sources"])
        sources = value.result.sources if value else ()
        ordered = bool(value and value.links == tuple((t,) for t in refs))
        tally["exact"] += int(raw)
        tally["correct_sources"] += int(ordered)
        tally["wrong_read"] += int(value is not None and not raw)
        tally["unearned"] += int(raw and not (ok and ordered))
        tally["without_continuation"] += int(matches(target, carry, basis))
        withheld = []
        for ref in refs:
            altered = replay(events, skip=ref).recall(question, 1)
            withheld.append(altered is None)
            tally["removed"] += 1
            tally["read_after_deletion"] += int(altered is not None)
            tally["exact_after_deletion"] += int(matches(target, altered, basis))
        passed = bool(raw and ordered and ok and all(withheld) and carry is None)
        tally["strict"] += int(passed)
        both = both and passed
        outcomes.append(dict(anchors=sources, exact=raw, strict=passed, abstained=withheld))
    tally["both"] = int(both)
    return tally, dict(case=row["id"], plan=ok, worlds=outcomes)


@torch.no_grad()
def run(reader=PATH_NAME, seed=783409, repeats=3):
    from .path_holdout import cases

    torch.set_num_threads(1)
    seen, weights = verify(reader)
    path = ROOT / "results" / f"walk_{reader}_{seed}_{repeats}.json"
    if path.exists():
        raise FileExistsError(path)
    rows = cases(seed=seed, repeats=repeats)
    data = sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    basis, vocab = codebook()
    module = (PathBinder.load(reader), basis, Imprint.load(), Durability.load())
    total = Counter()
    category = {}
    details = []
    for row in rows:
        summary, detail = evaluate(row, module, seen)
        total.update(summary)
        category.setdefault(row["category"], Counter()).update(summary)
        details.append(detail)
    report = dict(
        name=reader,
        weights=weights,
        seed=seed,
        repeats=repeats,
        tokenizer=vocab,
        data=data,
        sources={
            s: digest(ROOT / s)
            for s in (
                "path_holdout.py",
                "path_binder.py",
                "concept_trace.py",
                "path_audit.py",
                "spoken_probe.py",
                "native_projection.py",
                "imprint.py",
                "durability.py",
                "adapters/n1_incremental.pt",
                "adapters/n1_durability.pt",
            )
        },
        scope="Independent phrasings. Each pair differs in one assertion. Exact is lexical projection without a language model. Strict requires the actual query path, answer, ordered singleton source for every step and no result after dropping any required observation or the propagated focus. Timing uses one simulated day. Events count repeated worlds. Later runs on the same set are diagnostic only.",
        total=total,
        by_category=category,
        details=details,
    )
    with path.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(dict(total), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", default=PATH_NAME)
    parser.add_argument("--seed", type=int, default=783409)
    parser.add_argument("--repeats", type=int, default=3)
    run(**vars(parser.parse_args()))
