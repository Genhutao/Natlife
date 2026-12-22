"""Check formal conditioning against all earlier training-only development branches."""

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
from .typed_actions_course import development, family_examples
from .typed_actions_develop import DEV, PRED, RAW, REPORT, metadata
from .typed_actions_roles import DEV_ROLES
from .typed_actions_select import generate

BRANCH = STORE / "typed_actions_conditioned_dev.json"
OBSERVED = STORE / "typed_actions_conditioned_verdicts.json"
PILOT = ROOT / "results/typed_actions_calibration.json"


def propose(fit, dev):
    base = torch.load(DEV, weights_only=True, map_location="cpu")
    roles = torch.load(DEV_ROLES, weights_only=True, map_location="cpu")
    check(
        base["info"] == metadata(fit, dev) and roles["fit"] == hashed(fit),
        "development inputs",
    )
    check(
        roles["source"] == digest(ROOT / "typed_actions_roles.py"), "changed role head"
    )
    base["model"]["roles"] = roles
    items = list(generate(base["model"], [q for q, _, _ in dev]))
    exact = sum(
        r["answer"] == encode(s)[0] for r, (_, s, _) in zip(items, dev, strict=True)
    )
    print(
        "predictions",
        len(items),
        "exact",
        exact,
        "formals",
        [item["diag"]["formals"] for item in items],
        flush=True,
    )
    commit(
        BRANCH,
        {
            "fit": hashed(fit),
            "questions": hashed(dev),
            "base": digest(DEV),
            "roles": digest(DEV_ROLES),
            "decoder": digest(ROOT / "typed_actions_select.py"),
            "submissions": items,
        },
    )


def check_branch(fit, dev):
    data = json.loads(BRANCH.read_text(encoding="utf8"))
    check(
        (data["fit"], data["questions"], data["base"], data["roles"])
        == (hashed(fit), hashed(dev), digest(DEV), digest(DEV_ROLES)),
        "branch drift",
    )
    check(data["decoder"] == digest(ROOT / "typed_actions_select.py"), "policy changed")
    prior = json.loads(REPORT.read_text(encoding="utf8"))
    check(
        prior["submissions"] == digest(PRED) and prior["details"] == digest(RAW),
        "wrong prior",
    )
    cache = json.loads(RAW.read_text(encoding="utf8"))
    old = {(r["index"], r["answer"]): r for r in cache["rows"]}
    pool = dict(family_examples(dev))
    problems = [
        (q, q, pool[s], {"index": i, "family": f}) for i, (q, s, f) in enumerate(dev)
    ]
    pending = []
    for i, (item, (q, s, _)) in enumerate(zip(data["submissions"], dev, strict=True)):
        check(item["question_sha256"] == fingerprint(q), "prompt changed")
        if (i, item["answer"]) not in old:
            pending.append((item, problems[i]))
    if not OBSERVED.exists():
        result = []
        if pending:
            outputs, suite = zip(*pending, strict=True)
            result = isolated(outputs, suite, ScopeScreen(fit), digest(BRANCH))
        commit(OBSERVED, {"source": digest(BRANCH), "results": result})
    live = json.loads(OBSERVED.read_text(encoding="utf8"))
    check(live["source"] == digest(BRANCH), "dev results stale")
    for (entry, (_, _, tests, meta)), row in zip(pending, live["results"], strict=True):
        check(
            all(row[k] == v for k, v in {**entry, **meta}.items())
            and row["total"] == len(tests),
            "wrong verdict",
        )
        old[row["index"], row["answer"]] = row
    results = [old[i, entry["answer"]] for i, entry in enumerate(data["submissions"])]
    original = prior["arms"]["previous"]["all"]
    scores = {}
    for name, subset in (
        ("all", results),
        ("family", results[:8]),
        ("reworded", results[8:]),
    ):
        scores[name] = {
            "questions": len(subset),
            "status": dict(Counter(r["status"] for r in subset)),
            "passed": sum(r["status"] == "small_cases_passed" for r in subset),
            "nonempty": sum(bool(r["answer"]) for r in subset),
            "passed_examples": sum(r["passed"] for r in subset),
            "examples": sum(r["total"] for r in subset),
        }
    chosen = scores["all"]

    def failed(r):
        return sum(
            r["status"].get(k, 0)
            for k in ("runtime", "missing", "timeout", "initialization", "syntax")
        )

    better = (
        failed(chosen) < failed(original)
        and chosen["passed"] >= original["passed"]
        and chosen["nonempty"] >= original["nonempty"]
    )
    summary = {
        "prior": digest(REPORT),
        "precommit": digest(BRANCH),
        "new_verdicts": digest(OBSERVED),
        "control": original,
        "formal": scores,
        "new_programs": len(pending),
        "qualifies": better,
        "criterion": "Strictly fewer execution or missing failures. Neither whole passes nor nonempty answers can fall.",
    }
    print("formal", chosen, "qualified", better, flush=True)
    print(commit(PILOT, summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("propose", "evaluate"))
    step = p.parse_args().action
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, rows, _ = snapshot()
    fit, dev = development(rows)
    if step == "propose":
        propose(fit, dev)
    else:
        check_branch(fit, dev)


if __name__ == "__main__":
    main()
