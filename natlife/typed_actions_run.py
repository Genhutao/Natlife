"""Freeze the complete new experiment before importing any evaluation vectors."""

import argparse
import ast
import json
from collections import Counter

import torch

from . import compositional_trajectory_windows as window
from . import program_actions_run as earlier
from .compositional_trajectory_run import ROOT, STORE, check
from .compositional_trajectory_transfer import isolated
from .construct_eval import clean
from .continual import digest
from .induction_eval import commit
from .induction_evidence import facts
from .program_actions_diagnostics import describe, layout
from .program_provenance import fingerprint
from .typed_actions_fit import MODEL, SEAL, choose, source_info

RECEIPT = STORE / "typed_actions_receipt.json"
DETAIL = STORE / "typed_actions_details.json"
REPORT = ROOT / "results/typed_actions.json"
SEED = 65447
FILES = ("typed_actions_run.py", "typed_actions_fresh.py", "typed_actions_reference.py")
COUNTS = {**earlier.SUITES, "new_rules": (6, 144), "renamed": (12, 432)}
CHUNKS = (
    ("challenge", "fresh", "new_rules", "whole_family"),
    ("sequence_transfer", "graph_transfer"),
    ("original_wording", "rewritten", "renamed"),
)


def tasks():
    from .typed_actions_fresh import QUESTIONS, rephrase

    groups = earlier.groups()
    groups["new_rules"] = [(q, i) for i, q in enumerate(QUESTIONS)]
    groups["renamed"] = [(rephrase(t), t) for _, t in groups["original_wording"]]
    check(tuple(groups) == tuple(COUNTS), "group drift")
    check(all(len(groups[k]) == n for k, (n, _) in COUNTS.items()), "suite size")
    prompts = [q for group in groups.values() for q, _ in group]
    check(len(set(prompts)) == len(prompts) == 126, "question duplicates")
    return groups


def metadata(upstream):
    return {
        "training": source_info(upstream),
        "sources": {k: digest(ROOT / k) for k in FILES},
        "new_rule_seed": SEED,
        "window_seed": earlier.SEEDS["window_cases"],
    }


def load(info):
    checkpoint = torch.load(MODEL, weights_only=True, map_location="cpu")
    check(checkpoint["training"] == info["training"], "model manifest changed")
    check(
        checkpoint["architecture"]["selection"] == choose(),
        "changed development selection",
    )
    return checkpoint


def predictions(saved, groups):
    if saved["architecture"]["selection"] == "formal":
        from .typed_actions_select import generate
    else:
        from .typed_actions_decode import generate
    result = {}
    for name, items in groups.items():
        result[name] = list(generate(saved["model"], [q for q, _ in items]))
        print("generated", name, len(items), flush=True)
    return result


def seal(info):
    if SEAL.exists() or RECEIPT.exists():
        raise FileExistsError("already frozen")
    stamp = digest(MODEL)
    saved = load(info)
    frozen = predictions(saved, tasks())
    check(stamp == digest(MODEL), "model changed")
    stamp_seal = commit(
        SEAL,
        {
            "checkpoint": stamp,
            "info": info,
            "architecture": saved["architecture"],
            "frozen": frozen,
        },
    )
    commit(RECEIPT, {"checkpoint": stamp, "seal": stamp_seal})
    print("sealed", stamp_seal, flush=True)


def validate(stamp, info, groups, regenerate):
    check(
        {"checkpoint": digest(MODEL), "seal": stamp}
        == json.loads(RECEIPT.read_text(encoding="utf8")),
        "receipt drift",
    )
    saved = load(info)
    record = json.loads(SEAL.read_text(encoding="utf8"))
    check(
        record["info"] == info and record["checkpoint"] == digest(MODEL), "wrong model"
    )
    check(
        record["architecture"] == saved["architecture"]
        and tuple(record["frozen"]) == tuple(COUNTS),
        "wrong arms",
    )
    for name, branch in record["frozen"].items():
        for item, (q, _) in zip(branch, groups[name], strict=True):
            check(item["question_sha256"] == fingerprint(q), "changed prompt")
            check(
                set(item) == {"answer", "diag", "question_sha256"},
                "extra submission fields",
            )
    if regenerate:
        check(predictions(saved, groups) == record["frozen"], "regeneration mismatch")
    return record


def suite(name, groups, sources):
    if name not in ("new_rules", "renamed"):
        return earlier.suite(name, groups, sources)
    from .typed_actions_reference import examples

    result = []
    for i, (q, spec) in enumerate(groups[name]):
        test = (
            examples(spec, SEED)
            if name == "new_rules"
            else window.vectors(spec, earlier.SEEDS["window_cases"])
        )
        result.append((q, q, test, {"group": name, "index": i}))
    return result


def inspect(name, branch, problems, rows, screen, layouts, controls):
    from .induction_audit import family

    for answer, (q, p, tests, meta), row in zip(branch, problems, rows, strict=True):
        check(
            all(row[k] == value for k, value in {**answer, **meta}.items()),
            "changed submission",
        )
        check(
            row["question_sha256"] == fingerprint(p) and row["total"] == len(tests),
            "changed test",
        )
        check(row["origin"] == screen.check(q, p, row["answer"]), "changed origin")
        check(row["static"] == clean(row["answer"]), "changed syntax")
    result = facts(rows, *COUNTS[name])
    result.update(describe(rows, layouts))
    result.update(
        nonempty=sum(bool(r["answer"]) for r in rows),
        static_clean=sum(r["static"] for r in rows),
        same_question=sum(r["origin"]["same_question"] for r in rows),
        scoped_training_match=sum(r["origin"]["scoped_match"] for r in rows),
        independent_new_shape=sum(
            r["status"] == "small_cases_passed"
            and not r["origin"]["overlap"]
            and family(r["answer"]) not in controls
            for r in rows
        ),
        choices=dict(Counter(r["diag"].get("mode", "none") for r in rows)),
        actual_arity_match=sum(
            bool(r["answer"])
            and len(ast.parse(r["answer"]).body[0].args.args) == len(problem[2][0][0])
            for r, problem in zip(rows, problems, strict=True)
        ),
        predicted_arity_match=sum(
            r["diag"].get("formals") == len(problem[2][0][0])
            for r, problem in zip(rows, problems, strict=True)
        ),
    )
    if name == "whole_family":
        result["by_family"] = {
            f: facts([r for r in rows if r["family"] == f], 8, 208)
            for f in earlier.FAMILIES
        }
    return result


def previous():
    prior = json.loads(earlier.REPORT.read_text(encoding="utf8"))
    check(
        prior["seal"] == digest(earlier.SEAL)
        and prior["details"] == digest(earlier.DETAIL),
        "previous evidence drift",
    )
    raw = json.loads(earlier.DETAIL.read_text(encoding="utf8"))
    check(raw["seal"] == prior["seal"], "previous verdicts")
    return prior, raw["suites"]


def compare(old, new):
    first_runtime = fixed_runtime = lost_runtime = wins = losses = changed = 0
    for a, b in zip(old, new, strict=True):
        check(
            a["question_sha256"] == b["question_sha256"] and a["total"] == b["total"],
            "different questions",
        )
        left = a["status"]
        right = b["status"]
        completed = right in ("wrong", "small_cases_passed")
        first_runtime += int(left == "runtime")
        fixed_runtime += int(left == "runtime" and completed)
        lost_runtime += int(
            left in ("wrong", "small_cases_passed") and right == "runtime"
        )
        wins += int(left != "small_cases_passed" and right == "small_cases_passed")
        losses += int(left == "small_cases_passed" and right != "small_cases_passed")
        changed += int(a["submission"] != b["submission"])
    return {
        "changed": changed,
        "prior_runtime": first_runtime,
        "runtime_to_completed": fixed_runtime,
        "completed_to_runtime": lost_runtime,
        "won_whole": wins,
        "lost_whole": losses,
    }


def judge(full, info, audit):
    from .induction_audit import family

    stamp = digest(SEAL)
    groups = tasks()
    record = validate(stamp, info, groups, audit)
    check(digest(SEAL) == stamp, "seal drift")
    # First read of prior verdicts or evaluation vectors occurs after full verification.
    old, prior = previous()
    check(
        old["training"]["historical_and_courses"]
        == info["training"]["upstream"]["historical_and_courses"],
        "different full corpus",
    )
    sources = {s for _, s, _ in full}
    screen = earlier.ScopeScreen(full)
    layouts = {layout(s) for s in sources}
    controls = {family(s) for s in sources | screen.normalized}
    cache = (
        json.loads(DETAIL.read_text(encoding="utf8"))
        if audit or DETAIL.exists()
        else {"seal": stamp, "suites": {}}
    )
    check(cache["seal"] == stamp, "stale results")
    summary = {
        "protocol": "One precommitted answer per task. No pooling or grading during inference. "
        "All previous cases are repeated regression, new_rules is separately authored.",
        "attempts": 1,
        "complexity_checked": False,
        "pyodide": "0.27.7",
        "metadata": info,
        "architecture": record["architecture"],
        "seal": stamp,
        "model": record["checkpoint"],
        "prior_report": digest(earlier.REPORT),
        "training_layouts": len(layouts),
        "suites": {},
        "paired_changes": {},
    }
    for chunk in CHUNKS:
        problems = {k: suite(k, groups, sources) for k in chunk}
        check(
            all(k in cache["suites"] for k in chunk)
            or all(k not in cache["suites"] for k in chunk),
            "partial cache",
        )
        if not audit and chunk[0] not in cache["suites"]:
            submissions = [r for k in chunk for r in record["frozen"][k]]
            suite_items = [r for k in chunk for r in problems[k]]
            verdicts = isolated(submissions, suite_items, screen, stamp)
            cursor = 0
            for name in chunk:
                n = COUNTS[name][0]
                cache["suites"][name] = verdicts[cursor : cursor + n]
                cursor += n
            check(cursor == len(verdicts), "verdict count")
            commit(DETAIL, cache)
        for name in chunk:
            rows = cache["suites"][name]
            scores = inspect(
                name,
                record["frozen"][name],
                problems[name],
                rows,
                screen,
                layouts,
                controls,
            )
            summary["suites"][name] = scores
            if name in prior:
                summary["paired_changes"][name] = compare(prior[name], rows)
            print(
                name,
                "independent",
                scores["independent_pass_upper_bound"],
                "runtime",
                scores["status"].get("runtime", 0),
                "samples",
                scores["samples_passed"],
                flush=True,
            )
        check(
            digest(MODEL) == record["checkpoint"] and digest(SEAL) == stamp,
            "changed during judging",
        )
    check(set(cache["suites"]) == set(COUNTS), "unexpected results")
    triplets = zip(
        *(cache["suites"][k] for k in ("original_wording", "rewritten", "renamed")),
        strict=True,
    )
    triples = list(triplets)
    summary["wording_triples"] = {
        "all_same": sum(len({r["answer"] for r in triple}) == 1 for triple in triples),
        "all_independent": sum(
            all(
                r["status"] == "small_cases_passed" and not r["origin"]["overlap"]
                for r in triple
            )
            for triple in triples
        ),
    }
    summary["detail"] = digest(DETAIL)
    if audit:
        check(
            json.loads(REPORT.read_text(encoding="utf8")) == summary,
            "published summary differs",
        )
        print("audited", digest(REPORT), flush=True)
    else:
        print("report", commit(REPORT, summary), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["seal", "judge", "audit", "all"])
    step = p.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    full, _, upstream = earlier.snapshot()
    info = metadata(upstream)
    if step in ("seal", "all"):
        seal(info)
    if step in ("judge", "audit", "all"):
        judge(full, info, step == "audit")


if __name__ == "__main__":
    main()
