"""A training-only comparison. No challenge inputs, vectors or prior responses."""

import argparse
import json
from collections import Counter

import torch

from .compositional_trajectory_run import ROOT, STORE, check
from .compositional_trajectory_transfer import isolated
from .continual import digest
from .induction_eval import commit
from .program_actions import encode
from .program_actions_run import ScopeScreen, hashed, snapshot
from .program_provenance import fingerprint
from .typed_actions_course import EXPERIMENT, development, family_examples
from .typed_actions_model import train

DEV = STORE / "typed_actions_dev.pt"
PRED = STORE / "typed_actions_dev_pred.json"
RAW = STORE / "typed_actions_dev_details.json"
REPORT = ROOT / "results/typed_actions_dev.json"
FILES = ("typed_actions_course.py", "typed_actions.py", "typed_actions_model.py")


def metadata(fit, dev):
    return {
        "fit": hashed(fit),
        "development": hashed(dev),
        "source": {name: digest(ROOT / name) for name in FILES},
        "interventions": digest(EXPERIMENT),
    }


def fit_model(fit, dev):
    info = metadata(fit, dev)
    model, stats = train(fit, fit)
    tmp = DEV.with_suffix(".pending")
    torch.save({"model": model, "stats": stats, "info": info}, tmp)
    tmp.replace(DEV)
    print("trained", stats, flush=True)


def propose(fit, dev):
    from .typed_actions_decode import compare

    data = torch.load(DEV, weights_only=True, map_location="cpu")
    check(data["info"] == metadata(fit, dev), "wrong pilot training")
    questions = [q for q, _, _ in dev]
    branches = compare(data["model"], questions)
    report = {
        "info": data["info"],
        "architecture": data["stats"],
        "predictions": branches,
        "decoder": digest(ROOT / "typed_actions_decode.py"),
        "weights": digest(DEV),
    }
    for name, items in branches.items():
        exact = [
            int(row["answer"] == encode(s)[0])
            for row, (_, s, _) in zip(items, dev, strict=True)
        ]
        print(
            name,
            "exact",
            sum(exact),
            "nonempty",
            sum(bool(r["answer"]) for r in items),
            flush=True,
        )
    print("development predictions", commit(PRED, report), flush=True)


def evaluate(fit, dev):
    stamp = digest(PRED)
    data = json.loads(PRED.read_text(encoding="utf8"))
    check(
        data["info"] == metadata(fit, dev) and data["weights"] == digest(DEV),
        "wrong dev artifacts",
    )
    check(
        data["decoder"] == digest(ROOT / "typed_actions_decode.py"),
        "pilot decoder changed",
    )
    screen = ScopeScreen(fit)
    inputs = dict(family_examples(dev))
    problems = [
        (q, q, inputs[s], {"index": i, "family": f}) for i, (q, s, f) in enumerate(dev)
    ]
    unique = {}
    for branch in data["predictions"].values():
        for i, (row, (q, _, _)) in enumerate(zip(branch, dev, strict=True)):
            check(row["question_sha256"] == fingerprint(q), "prompt drift")
            unique[i, row["answer"]] = (row, problems[i])
    if not RAW.exists():
        outputs, suite = zip(*unique.values(), strict=True)
        results = isolated(outputs, suite, screen, stamp)
        commit(RAW, {"source": stamp, "rows": results})
    raw = json.loads(RAW.read_text(encoding="utf8"))
    check(raw["source"] == stamp, "changed development predictions")
    mapped = {}
    for (i, answer), row in zip(unique, raw["rows"], strict=True):
        check(
            row["submission"] == fingerprint(answer)
            and row["index"] == i
            and row["answer"] == answer,
            "changed verdict",
        )
        mapped[i, answer] = row
    report = {
        "protocol": "Development on teaching data only. Three independent branches. Identical same-prompt outputs share a single WASM verdict. No pooling.",
        "metadata": data["info"],
        "architecture": data["architecture"],
        "weights": data["weights"],
        "submissions": stamp,
        "decoder": data["decoder"],
        "details": digest(RAW),
        "distinct_submissions": len(unique),
        "arms": {},
    }
    for name, branch in data["predictions"].items():
        entries = [mapped[i, item["answer"]] for i, item in enumerate(branch)]
        report["arms"][name] = {}
        for label, rows in (
            ("all", entries),
            ("family", entries[:8]),
            ("reworded", entries[8:]),
        ):
            score = {
                "questions": len(rows),
                "status": dict(Counter(r["status"] for r in rows)),
                "passed": sum(r["status"] == "small_cases_passed" for r in rows),
                "no_fit_overlap_passed": sum(
                    r["status"] == "small_cases_passed" and not r["origin"]["overlap"]
                    for r in rows
                ),
                "passed_examples": sum(r["passed"] for r in rows),
                "examples": sum(r["total"] for r in rows),
                "nonempty": sum(bool(r["answer"]) for r in rows),
            }
            report["arms"][name][label] = score
        print(name, report["arms"][name]["all"], flush=True)
    print("pilot", commit(REPORT, report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("fit", "propose", "evaluate"))
    step = parser.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, rows, _ = snapshot()
    fit, dev = development(rows)
    if step == "fit":
        fit_model(fit, dev)
    elif step == "propose":
        propose(fit, dev)
    else:
        evaluate(fit, dev)


if __name__ == "__main__":
    main()
