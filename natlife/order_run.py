"""Freeze every prediction before isolated execution. Report compiler assistance separately."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from random import Random

import torch

from . import program_actions_run as programs
from . import typed_actions_run as prior
from .compositional_trajectory_run import check
from .compositional_trajectory_transfer import isolated
from .continual import digest
from .induction_audit import family
from .induction_eval import commit
from .induction_evidence import facts
from .order_course import corpus, negatives
from .order_fit import MODEL, ROOT, STORE, info
from .order_fragments import fragments
from .order_program import lower
from .order_reader import Decoder, surface
from .program_provenance import fingerprint, structural

SEAL = STORE / "order_seal.json"
RECEIPT = STORE / "order_receipt.json"
DETAIL = STORE / "order_verdicts.json"
REPORT = ROOT / "results/order_program.json"
FRESH = "independent_language"
CHUNKS = ((FRESH,), *prior.CHUNKS)
SIZES = {**prior.COUNTS, FRESH: (24, 24 * 48)}
SOURCES = ("order_run.py", "order_verify.py", "order_unseen.py", "order_unseen_gold.py")
SEED = 47521


def tasks():
    from .order_unseen import QUESTIONS

    groups = prior.tasks()
    groups[FRESH] = [(q, i) for i, q in enumerate(QUESTIONS)]
    prompts = [surface(q) for group in groups.values() for q, _ in group]
    check(len(set(prompts)) == len(prompts) == 150, "changed question count")
    return groups


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def generate(learned, backup, queries):
    """Neither reference programs nor test inputs are supplied to either expert."""
    result = []
    rest = []
    for q, (plan, s, prob) in zip(queries, Decoder(learned).read(queries), strict=True):
        if s >= 0.5:
            label = dict(
                mode="order",
                formals=plan.arity,
                plan=list(plan.tokens()),
                support=round(s, 6),
                joint=round(prob, 6),
            )
            result.append(dict(question_sha256=fingerprint(q), answer=lower(plan), diag=label))
        else:
            rest.append(q)
            result.append(None)
    if rest:
        if backup["architecture"]["selection"] == "formal":
            from .typed_actions_select import generate as alternate
        else:
            from .typed_actions_decode import generate as alternate
        others = iter(alternate(backup["model"], rest))
        for i, entry in enumerate(result):
            if entry is None:
                result[i] = next(others)
                check(result[i]["question_sha256"] == fingerprint(queries[i]), "changed fallback order")
        check(next(others, None) is None, "unexpected fallback")
    return result


def predict(groups, learned, backup):
    answers = {}
    for key, group in groups.items():
        answers[key] = generate(learned, backup, [q for q, _ in group])
        print("generated", key, len(group), flush=True)
    return answers


def materials(groups):
    full, course, upstream = programs.snapshot()
    train, _ = corpus()
    model = torch.load(MODEL, map_location="cpu", weights_only=True)
    meta = model["report"]
    check(meta["meta"] == info(upstream, train, negatives(course)), "reader source drift")
    old = prior.metadata(upstream)
    backup = prior.load(old)
    text = {surface(q) for q, _ in train + fragments()}
    text.update(surface(q) for q in negatives(course))
    check(
        all(surface(q) not in text for group in groups.values() for q, _ in group),
        "repeated course text",
    )
    details = dict(
        learned=meta,
        model=digest(MODEL),
        prior=digest(prior.MODEL),
        programs=upstream,
        method=backup["architecture"]["selection"],
        support=0.5,
        seed=SEED,
        sources={p: digest(ROOT / p) for p in SOURCES},
        parent=old,
    )
    return full, train, details, model["model"], backup


def seal(groups, metadata, model, backup):
    if any(p.exists() for p in (SEAL, RECEIPT, DETAIL, REPORT)):
        raise FileExistsError("existing experiment")
    answers = predict(groups, model, backup)
    check(
        metadata["model"] == digest(MODEL) and metadata["prior"] == digest(prior.MODEL), "weight drift"
    )
    stamp = commit(SEAL, dict(metadata=metadata, answers=answers))
    commit(RECEIPT, dict(seal=stamp))
    print("sealed", stamp, flush=True)


def verified(groups, metadata):
    stamp = digest(SEAL)
    check(load(RECEIPT) == {"seal": stamp}, "seal drift")
    raw = load(SEAL)
    check(raw["metadata"] == metadata and list(raw["answers"]) == list(groups), "context drift")
    for name, group in groups.items():
        for item, (q, _) in zip(raw["answers"][name], group, strict=True):
            check(
                item["question_sha256"] == fingerprint(q)
                and set(item) == {"answer", "diag", "question_sha256"},
                "wrong submission",
            )
    return stamp, raw["answers"]


def vectors(name, groups, sources):
    if name != FRESH:
        return prior.suite(name, groups, sources)
    from .order_unseen_gold import GOLD
    from .order_verify import inputs

    rng = Random(SEED)
    return [
        (q, q, list(inputs(p, rng, n=48)), dict(group=name, index=i))
        for (q, i), p in zip(groups[name], GOLD, strict=True)
    ]


def score(name, rows, answers, suite, screen, implied, forms):
    from .construct_eval import clean

    for row, answer, (q, p, test, meta) in zip(rows, answers, suite, strict=True):
        check(all(row[k] == v for k, v in {**answer, **meta}.items()), "submission drift")
        check(len(test) == row["total"] and fingerprint(p) == row["question_sha256"], "question drift")
        check(row["origin"] == screen.check(q, p, answer["answer"]), "changed course provenance")
        check(row["static"] == clean(row["answer"]), "changed static audit")
    result = facts(rows, *SIZES[name])
    counts = Counter()
    for row in rows:
        ok = row["status"] == "small_cases_passed"
        clear = ok and not row["origin"]["overlap"]
        compiled = row["diag"].get("mode") == "order"
        compiled_seen = structural(row["answer"]) in implied
        related = family(row["answer"]) in forms
        counts.update(
            compiled=int(compiled),
            compiled_pass=int(compiled and ok),
            prior_decoder_pass=int(not compiled and ok),
            unassisted_nonoverlap=int(not compiled and clear),
            seen_lowering=int(compiled_seen),
            pass_seen_lowering=int(compiled_seen and clear),
            new_lowering_nonoverlap=int(clear and not compiled_seen),
            novel_family_nonoverlap=int(clear and not related and not compiled_seen),
            static_clean=int(row["static"]),
        )
    result["attribution"] = dict(counts)
    if name == FRESH:
        from .order_unseen_gold import GOLD

        exact = [row["diag"].get("plan") == list(p.tokens()) for row, p in zip(rows, GOLD, strict=True)]
        passed = [r["status"] == "small_cases_passed" for r in rows]
        changed = [rows[i]["submission"] != rows[i + 1]["submission"] for i in range(0, 12, 2)]
        result["semantics"] = dict(
            correct=sum(exact),
            pairs=6,
            changed=sum(changed),
            paired_plans=sum(exact[i] and exact[i + 1] for i in range(0, 12, 2)),
            paired_pass=sum(passed[i] and passed[i + 1] for i in range(0, 12, 2)),
        )
    return result


def judge(groups, full, train, meta, learned, backup, audit=False):
    stamp, answers = verified(groups, meta)
    if audit:
        check(answers == predict(groups, learned, backup), "predictions changed")
    cache = load(DETAIL) if audit or DETAIL.exists() else {"seal": stamp, "verdicts": {}}
    check(cache["seal"] == stamp, "wrong verdict cache")
    sources = {s for _, s, _ in full}
    screen = programs.ScopeScreen(full)
    # Stronger diagnostic than checking the actual training programs. Treat
    # *all* possible lowerings of supervised plans as familiar code as well.
    implied = {lower(p) for p in {p for q, p in train}}
    known = {structural(s) for s in implied}
    forms = {family(s) for s in implied | sources | screen.normalized}
    result = dict(
        protocol="One sealed submission per question. Compiled and unassisted outputs separated; unseen prompt does not imply unseen procedure.",
        attempts=1,
        metadata=meta,
        seal=stamp,
        pyodide="0.27.7",
        complexity_checked=False,
        strict_control_programs=len(known),
        suites={},
    )
    for chunk in CHUNKS:
        cases = {k: vectors(k, groups, sources) for k in chunk}
        present = [name in cache["verdicts"] for name in chunk]
        check(all(present) or not any(present), "incomplete group")
        if not audit and not any(present):
            submissions = [s for k in chunk for s in answers[k]]
            batch = [item for k in chunk for item in cases[k]]
            tested = isolated(submissions, batch, screen, stamp)
            cur = 0
            for name in chunk:
                size = SIZES[name][0]
                cache["verdicts"][name] = tested[cur : cur + size]
                cur += size
            check(cur == len(tested), "wrong output count")
            commit(DETAIL, cache)
        for name in chunk:
            data = score(name, cache["verdicts"][name], answers[name], cases[name], screen, known, forms)
            result["suites"][name] = data
            print(name, data["passed"], "/", data["questions"], data["attribution"], flush=True)
        check(
            stamp == digest(SEAL)
            and meta["model"] == digest(MODEL)
            and meta["prior"] == digest(prior.MODEL),
            "changed assets",
        )
    check(set(cache["verdicts"]) == set(SIZES), "wrong suites")
    result["detail"] = digest(DETAIL)
    if audit:
        check(load(REPORT) == result, "audit mismatch")
        print("audited", digest(REPORT), flush=True)
    else:
        print("written", commit(REPORT, result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "all", "audit"))
    step = parser.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    groups = tasks()
    full, train, meta, model, backup = materials(groups)
    if step in ("seal", "all"):
        seal(groups, meta, model, backup)
    if step in ("judge", "all", "audit"):
        judge(groups, full, train, meta, model, backup, step == "audit")


if __name__ == "__main__":
    main()
