"""Locate wording failures before the first generated action.

Only run after the corresponding matched and warehouse submissions are frozen.
The factor targets below are diagnostics, not inputs to any generator.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch

from .continual import digest
from .order_concepts import targets
from .program_actions_run import hashed
from .program_binder import pad, vector
from .program_binder_fit import RESULTS, ROOT, path, teaching
from .program_binder_reader import FIELDS, reader_data
from .program_binder_run import TrainingScreen, check, load, once, partition, verify, writer
from .program_binder_transfer import exposure, matched


@torch.inference_mode()
def score(net, cases, labels):
    records = []
    total = Counter()
    on, reliable = 0, 0.0
    for i in range(0, len(cases), 64):
        part = cases[i : i + 64]
        inputs = pad([vector(c.question, net.vocab) for c in part])
        probabilities = [z.softmax(1) for z in net.net.reader(inputs[:, :, 0])]
        matrix = torch.stack([z.argmax(1) for z in probabilities], 1).tolist()
        reliable += float(probabilities[0][:, 1].sum())
        for case, prediction in zip(part, matrix, strict=True):
            decoded = {k: values[j] for k, values, j in zip(FIELDS, labels, prediction, strict=True)}
            record = {"support": 0} if case.plan is None else targets(case.plan)
            on += int(decoded["support"] == 1)
            failures = [key for key in record if decoded[key] != record[key]]
            total.update({key: int(decoded[key] == record[key]) for key in record})
            total["all"] += int(not failures)
            total["excluding_support"] += int(case.plan is not None and not (set(failures) - {"support"}))
            records.append((case.pair, failures, prediction))
    return dict(
        questions=len(cases), predicted_supported=on, mean_support=round(reliable / len(cases), 6),
        correct=dict(total), predictions=hashed(records),
    )


def evaluate(label, destination, audit=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, info, raw = teaching()
    standard = partition(train, raw)
    screen = TrainingScreen(train)
    views, warehouse = matched(standard, screen)
    design = load(path(label + "_design", ".json"))
    tags = list(design["source_labels"])
    stamp, frozen = verify(label, views, info, tags)
    check(stamp == design["seal"] and all(digest(ROOT / k) == v for k, v in design["code"].items()),
          "matched design drift")
    groups = {
        "history": [c for c in standard if c.plan is None],
        "order_original": [c for c in standard if c.group == "order_original"],
        "order_rephrased": [c for c in standard if c.group == "order_rephrased"],
        "warehouse_control": views[:24], "warehouse": warehouse,
        "tournament_control": views[24:48], "tournament": views[48:],
    }
    report = dict(
        scope="After-seal diagnostics of the reader only. Historical support targets indicate membership "
              "in this ordered synthetic curriculum. Full factor agreement is not execution.",
        matched_seal=stamp, code=digest(ROOT / "program_binder_language_audit.py"), models={},
    )
    record = load(path("reader_training", ".json", RESULTS))
    vocab = writer(tags[0]).vocab
    classes, _, _ = reader_data(train, vocab)
    check(hashed(classes) == record["labels"], "original label mapping changed")
    for tag in tags:
        previous = design["source_labels"][tag]
        receipt = load(path(previous + "_receipt", ".json"))
        prior, _ = verify(previous, warehouse, info, receipt["tags"])
        check(tag in receipt["tags"], "missing pressure arm")
        model = writer(tag)
        check(model.vocab == vocab, "input vocabulary drift")
        data = {name: score(model, cases, classes) for name, cases in groups.items()}
        report["models"][tag] = dict(
            warehouse_seal=prior, source=frozen["manifest"]["weights"][tag],
            factor_scores=data, auxiliary_overlap=exposure(tag, groups),
        )
        print(tag, {k: (v["predicted_supported"], v["correct"]["all"], v["questions"])
                    for k, v in data.items()}, flush=True)
    output = path(destination, ".json", RESULTS)
    if audit:
        check(report == load(output), "language audit drift")
    else:
        once(output, report)
    print("language check", digest(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("destination")
    parser.add_argument("--audit", action="store_true")
    evaluate(**vars(parser.parse_args()))

