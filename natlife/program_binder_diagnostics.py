"""Developmental diagnostics only. Generated programs are inspected solely as ASTs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import zip_longest

import torch

from .construct_eval import clean
from .continual import digest
from .program_actions import Invalid, encode
from .program_actions_run import hashed
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_run import check, generate, load, once, partition, verify, writer
from .program_provenance import structural

ABLATIONS = {
    "without_question": dict(text=False),
    "without_conditional_attention": dict(attention=False),
    "without_relative_binding": dict(binding=False),
    "without_frame_features": dict(scope=False, binding=False),
}


@lru_cache(maxsize=12000)
def actions(code):
    if not code:
        return ()
    try:
        return encode(code)[1]
    except (Invalid, SyntaxError, OverflowError, RecursionError, ValueError):
        return ()


def first_difference(actual, expected):
    if not actual:
        return "invalid_derivation", 0
    for index, (chosen, target) in enumerate(zip_longest(actual, expected)):
        if chosen == target:
            continue
        if not chosen or not target:
            return "truncated_or_extended", index
        slot, _, decision = target
        predicted = chosen[2]
        if slot == "root":
            kind = "arity"
        elif slot in ("outer", "name") or decision[0] == predicted[0] == "load":
            kind = "binding"
        elif slot == "stmt":
            kind = "block_end" if "stop" in (predicted[0], decision[0]) else "statement"
        elif slot in ("math", "compare"):
            kind = "operator"
        elif decision[0] == predicted[0] == "literal":
            kind = "literal"
        else:
            kind = slot
        return kind, index
    return "match", len(actual)


def score(cases, rows):
    groups = defaultdict(Counter)
    errors = defaultdict(Counter)
    records = []
    for case, row in zip(cases, rows, strict=True):
        reference = actions(case.reference)
        check(reference, "unencodable reference")
        code = row["answer"]
        result = actions(code)
        kind, pos = first_difference(result, reference)
        group = case.group
        records.append(dict(
            error=kind, position=pos, reference_steps=len(reference), emitted=len(result),
            question=row["question_sha256"], answer=hashed(code), group=group,
        ))
        groups[group].update(
            questions=1, ended=int(row["diag"]["ended"]), same_actions=int(kind == "match"),
            same_structure=int(structural(code) == structural(case.reference)),
            static=int(clean(code)), prefix_actions=pos, reference_actions=len(reference),
        )
        errors[group][kind] += 1
    return dict(
        by_group={g: dict(s) for g, s in groups.items()},
        first_error={g: dict(s) for g, s in errors.items()},
        decisions=hashed(records),
    ), records


def diagnose(label, tags, audit):
    result_file = path(label + "_diagnostics", ".json", RESULTS)
    details_file = path(label + "_differences", ".json")
    train, info, raw = teaching()
    cases = partition(train, raw)
    seal, frozen = verify(label, cases, info, tags)
    report = dict(
        note="Static diagnostics only, no execution. Exact agreement with scoped grammar actions. "
        "A different derivation need not be wrong. Inference ablations keep legality rules unchanged.",
        seal=seal, code=digest(ROOT / "program_binder_diagnostics.py"), ablations=ABLATIONS,
        models={},
    )
    details = {}
    questions = [c.question for c in cases]
    for tag in tags:
        base = frozen["answers"][tag]
        report["models"][tag] = {}
        details[tag] = {}
        options = {"full": {}}
        if tag != "recall":
            options.update(ABLATIONS)
            net = writer(tag)
            if hasattr(net.net, "use_factors"):
                options["without_factor_reader"] = {"disable_factors": True}
        for key, flags in options.items():
            if flags.get("disable_factors", False):
                net.net.use_factors = False
                try:
                    rows = generate(net, questions)
                finally:
                    net.net.use_factors = True
            else:
                rows = base if not flags else generate(net, questions, **flags)
            metrics, items = score(cases, rows)
            report["models"][tag][key] = metrics
            details[tag][key] = items
            print(tag, key, {g: d["same_actions"] for g, d in metrics["by_group"].items()}, flush=True)
    if audit:
        check(details == load(details_file), "static decisions drift")
        report["details"] = digest(details_file)
        check(report == load(result_file), "summary drift")
        print("audited diagnostics", digest(result_file), flush=True)
    else:
        report["details"] = once(details_file, details)
        print("diagnostics", once(result_file, report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--audit", action="store_true")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    diagnose(**vars(parser.parse_args()))

