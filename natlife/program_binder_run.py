"""Freeze developmental submissions before isolated execution and verify their provenance.

Only the teaching pilot and the public synthetic ordered training development
partition are used.  The challenge runner and prior judgments are never called.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from random import Random
from time import monotonic

import torch

from .compositional_trajectory_transfer import isolated
from .construct_eval import clean
from .continual import digest
from .induction_audit import family
from .induction_eval import commit
from .order_concepts import canonical
from .order_course import describe
from .order_program import lower
from .program_actions import Invalid, encode
from .program_actions_run import ScopeScreen, hashed
from .program_binder import Writer
from .program_binder_fit import RESULTS, ROOT, path, peak_mb, teaching
from .program_provenance import fingerprint, structural
from .program_recall import Writer as LexicalWriter
from .typed_actions_course import REMOVED, distort, family_examples

SEED = 669169
CHUNK = 28
FILES = (
    "program_binder_run.py", "program_binder.py", "program_binder_fit.py",
    "program_actions.py", "program_actions_run.py", "typed_actions_course.py",
    "program_recall.py", "order_verify.py", "order_course.py", "order_program.py",
    "construct_eval.py", "construct_flow.py", "induction_audit.py",
    "compositional_trajectory_transfer.py", "wasm_judge.py", "program_provenance.py",
    "graph_lessons.py", "structured_lessons.py", "sequence_curriculum.py",
    "compositional_stage_course.py", "compositional_trajectory_windows.py",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def once(file, content):
    if file.exists():
        raise FileExistsError(file)
    return commit(file, content)


@lru_cache(maxsize=10000)
def normalized(code):
    if not code:
        return None
    try:
        return encode(code)[0]
    except (Invalid, SyntaxError, OverflowError, RecursionError, ValueError):
        return None


@lru_cache(maxsize=10000)
def forms(code):
    return frozenset(family(x) for x in {code, normalized(code)} if x) - {None}


@dataclass(frozen=True)
class Problem:
    question: str
    reference: str
    family: str
    group: str
    pair: int
    plan: object = None

    def identity(self):
        attrs = self.plan.tokens() if self.plan is not None else ()
        return self.group, self.pair, self.family, self.question, self.reference, attrs


def partition(train, partitions):
    """Restore the original pilot, plus held forms and paired rephrasings."""
    history, pilot, ordered, held = partitions
    variants = defaultdict(list)
    for q, source, _ in history:
        variants[source].append(q)
    cases, matches = [], []
    for i, (q, s, kind) in enumerate(pilot):
        group = "excluded_families" if kind in REMOVED else "pilot_reworded"
        cases.append(Problem(q, s, kind, group, i))
        if kind not in REMOVED:
            possible = [v for v in variants[s] if distort(v) == q]
            check(possible, "missing undistorted pilot question")
            matches.append(Problem(possible[0], s, kind, "pilot_original", i))
    cases.extend(matches)
    rng = Random(SEED)
    reserved = {x.reference for x in cases}
    exposure = {k for s in {s for _, s, _ in train} for k in forms(s)}
    for kind in REMOVED:
        candidates = sorted({s for _, s, f in history if f == kind and s not in reserved})
        eligible = [s for s in candidates if forms(s).isdisjoint(exposure)]
        for s in rng.sample(eligible, 8):
            q = rng.choice(variants[s])
            cases.append(Problem(q, s, kind, "excluded_extra", len(cases)))
    # Match the recurrent writer's public 179-question development selection.
    all_taught = {s for _, s, _ in history + ordered}
    prior_families = {family(s) for s in sorted(all_taught)}
    selected = {}
    convert = lru_cache(None)(lower)
    for q, p in held:
        if p not in selected:
            s = convert(p)
            if family(s) not in prior_families:
                selected[p] = (q, s)
    check(len(selected) == 179, "ordered development split changed")
    forbidden = {canonical(q) for q, _, _ in train} | {canonical(q) for q, _ in selected.values()}
    rewrites = []
    for i, (p, (q, s)) in enumerate(selected.items()):
        cases.append(Problem(q, s, "ordered", "order_original", i, p))
        for _ in range(256):
            other = describe(p, rng)
            if canonical(other) not in forbidden:
                break
        else:
            raise ValueError("could not draw a different surface")
        forbidden.add(canonical(other))
        rewrites.append(Problem(other, s, "ordered", "order_rephrased", i, p))
    cases.extend(rewrites)
    check(len(cases) == 414, "unexpected number of cases")
    check(len({c.question for c in cases}) == len(cases), "duplicate question")
    check(not {c.question for c in cases}.intersection(q for q, _, _ in train), "raw prompt overlap")
    check(not {structural(c.reference) for c in cases}.intersection(
        structural(s) for s in {s for _, s, _ in train}
    ), "reference implementation in training")
    return cases


def manifest(cases, info, tags):
    assets = {}
    for tag in tags:
        weight = path(tag, ".pt")
        report = path(tag + "_training", ".json", RESULTS)
        previous = load(report)
        check(previous["manifest"] == info and previous["sha256"] == digest(weight), "training drift")
        for name, expected in previous.get("extra_sources", {}).items():
            check(digest(ROOT / name) == expected, "additional source drift")
        assets[tag] = dict(model=digest(weight), training=digest(report))
    return dict(
        weights=assets, training=info, development=hashed([c.identity() for c in cases]),
        rewrite_seed=SEED, source={f: digest(ROOT / f) for f in FILES},
    )


def writer(tag):
    saved = torch.load(path(tag, ".pt"), map_location="cpu", weights_only=True)
    report = saved.pop("report")
    expected = dict(**report, sha256=digest(path(tag, ".pt")))
    check(expected == load(path(tag + "_training", ".json", RESULTS)), "training metadata drift")
    keys = {"terms", "units", "weights"} if tag == "recall" else {
        "vocab", "tags", "symbols", "edges", "options", "weights"
    }
    check(set(saved) == keys, "unexpected inference data")
    if report.get("architecture") == "factored":
        from .program_binder_factors import FactoredWriter

        net = FactoredWriter(saved, report["factor_widths"])
    else:
        net = LexicalWriter(saved) if tag == "recall" else Writer(saved)
    check(sum(p.numel() for p in net.net.parameters()) == report["parameters"], "parameter drift")
    check(all(p.isfinite().all() for p in net.net.parameters()), "invalid weights")
    return net


def generate(net, queries, **options):
    records = []
    for i in range(0, len(queries), 32):
        batch = queries[i : i + 32]
        answers = net.generate(batch, **options)
        for q, output in zip(batch, answers, strict=True):
            records.append(dict(question_sha256=fingerprint(q), **output))
    return records


def seal(label, cases, info, tags):
    target, receipt = path(label + "_seal", ".json"), path(label + "_receipt", ".json")
    if target.exists() or receipt.exists():
        raise FileExistsError("already sealed")
    stamp = manifest(cases, info, tags)
    queries = [c.question for c in cases]
    answers = {}
    for tag in tags:
        start = monotonic()
        answers[tag] = generate(writer(tag), queries)
        print("generated", tag, len(queries), round(monotonic() - start, 2), "s", peak_mb(), "MB", flush=True)
    check(manifest(cases, info, tags) == stamp, "metadata drift during generation")
    sha = once(target, dict(manifest=stamp, answers=answers))
    once(receipt, dict(seal=sha, development=stamp["development"], tags=tags))
    print("sealed", sha, flush=True)


def verify(label, cases, info, tags, regenerate=False):
    source = path(label + "_seal", ".json")
    receipt = load(path(label + "_receipt", ".json"))
    frozen = load(source)
    stamp = digest(source)
    check(receipt == dict(seal=stamp, development=frozen["manifest"]["development"], tags=tags),
          "seal receipt drift")
    check(frozen["manifest"] == manifest(cases, info, tags), "development manifest drift")
    check(list(frozen["answers"]) == tags, "unexpected branch")
    expected = [fingerprint(c.question) for c in cases]
    for tag, rows in frozen["answers"].items():
        check([x["question_sha256"] for x in rows] == expected, "question stream drift")
        check(all(set(r) == {"question_sha256", "answer", "diag"} for r in rows), "extra model outputs")
        if regenerate:
            check(generate(writer(tag), [c.question for c in cases]) == rows, "regeneration drift")
    return stamp, frozen


def tests_after_seal(cases):
    from .order_verify import inputs

    historical = dict(family_examples(
        (c.question, c.reference, c.family) for c in cases if c.plan is None
    ))
    output = []
    for i, c in enumerate(cases):
        if c.plan is None:
            tests = historical[c.reference]
        else:
            tests = list(inputs(c.plan, Random(SEED + 1000 + c.pair)))
        output.append((c.question, c.question, tests, dict(index=i, group=c.group, pair=c.pair)))
    return output


class TrainingScreen(ScopeScreen):
    def __init__(self, train):
        super().__init__(train)
        self.normalized_questions = {canonical(q) for q, _, _ in train}
        self.forms = {k for s in {s for _, s, _ in train} for k in forms(s)}

    def check(self, question, prompt, program):
        row = super().check(question, prompt, program)
        row["canonical_question"] = any(canonical(q) in self.normalized_questions for q in (question, prompt))
        row["same_erased_family"] = not forms(program).isdisjoint(self.forms)
        row["overlap"] |= row["canonical_question"] or row["same_erased_family"]
        return row


def judge_rows(label, frozen, cases, screen, stamp, audit):
    suite = tests_after_seal(cases)
    suite_hash = hashed(suite)
    keys = list(dict.fromkeys(
        (i, item["answer"]) for i in range(len(cases)) for items in frozen["answers"].values()
        for item in (items[i],)
    ))
    details = {}
    logs = {}
    for index in range(0, len(keys), CHUNK):
        part = keys[index : index + CHUNK]
        destination = path(f"{label}_part{index // CHUNK:03}", ".json")
        if not destination.exists() and not audit:
            jobs = [dict(question_sha256=fingerprint(cases[i].question), answer=src) for i, src in part]
            problems = [suite[i] for i, _ in part]
            results = isolated(jobs, problems, screen, stamp)
            once(destination, dict(seal=stamp, vectors=suite_hash, rows=results))
        batch = load(destination)
        check(batch["seal"] == stamp and batch["vectors"] == suite_hash, "stale judgment")
        logs[destination.name] = digest(destination)
        for (i, src), row in zip(part, batch["rows"], strict=True):
            q, prompt, tests, extra = suite[i]
            check(
                row["question_sha256"] == fingerprint(prompt) and row["answer"] == src
                and row["submission"] == fingerprint(src) and row["total"] == len(tests)
                and 0 <= row["passed"] <= row["total"]
                and (row["status"] == "small_cases_passed") == (row["passed"] == row["total"])
                and row["origin"] == screen.check(q, prompt, src)
                and row["static"] == clean(src)
                and all(row[k] == v for k, v in extra.items()), "judgment drift",
            )
            details[i, src] = row
        print("verified judgments", len(details), "/", len(keys), flush=True)
    return details, logs, suite_hash


def measure(cases, rows, screen):
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[c.group].append(i)
    groups["historical_pilot"] = [*groups["excluded_families"], *groups["pilot_reworded"]]
    groups["all_excluded_families"] = [*groups["excluded_families"], *groups["excluded_extra"]]
    scores = {}
    succeeded = []
    novel = []
    exact = []
    for c, row in zip(cases, rows, strict=True):
        success = row["status"] == "small_cases_passed"
        succeeded.append(success)
        exact.append(bool(normalized(row["answer"])) and normalized(row["answer"]) == normalized(c.reference))
        novel.append(
            success and row["static"] and row["diag"]["ended"] and bool(forms(row["answer"]))
            and not row["origin"]["overlap"] and forms(c.reference).isdisjoint(screen.forms)
        )
    for group, indices in groups.items():
        candidates = [rows[i] for i in indices]
        scores[group] = dict(
            questions=len(indices), cases=sum(r["total"] for r in candidates),
            passed_cases=sum(r["passed"] for r in candidates),
            passed=sum(succeeded[i] for i in indices),
            novel_candidate=sum(novel[i] for i in indices),
            reference_family_overlap=sum(not forms(cases[i].reference).isdisjoint(screen.forms) for i in indices),
            predicted_overlap=sum(r["origin"]["overlap"] for r in candidates),
            matched_reference=sum(exact[i] for i in indices),
            static=sum(r["static"] for r in candidates),
            ended=sum(r["diag"]["ended"] for r in candidates),
            statuses=dict(Counter(r["status"] for r in candidates)),
        )
    pairs = {}
    for key, left, right in (
        ("historical", "pilot_original", "pilot_reworded"),
        ("ordered", "order_original", "order_rephrased"),
    ):
        aa = {cases[i].pair: i for i in groups[left]}
        bb = {cases[i].pair: i for i in groups[right]}
        check(set(aa) == set(bb), "pair drift")
        idx = [(aa[k], bb[k]) for k in aa]
        check(all(cases[i].reference == cases[j].reference for i, j in idx), "pair mismatch")
        pairs[key] = dict(
            count=len(idx), both=sum(succeeded[i] and succeeded[j] for i, j in idx),
            original_only=sum(succeeded[i] and not succeeded[j] for i, j in idx),
            rewrite_only=sum(not succeeded[i] and succeeded[j] for i, j in idx),
            consistent_code=sum(bool(rows[i]["answer"]) and rows[i]["answer"] == rows[j]["answer"] for i, j in idx),
            both_novel=sum(novel[i] and novel[j] for i, j in idx),
        )
    return dict(groups=scores, pairs=pairs)


def judge(label, train, cases, info, tags, audit=False):
    report = path(label, ".json", RESULTS)
    if not audit and report.exists():
        raise FileExistsError("use audit to recheck an existing result")
    stamp, frozen = verify(label, cases, info, tags, regenerate=audit)
    screen = TrainingScreen(train)
    details, logs, suite_digest = judge_rows(label, frozen, cases, screen, stamp, audit)
    summary = dict(
        protocol="Development only. Excluded historical pilot families and unseen ordered combinations. "
        "Paired surfaces share test vectors. One frozen answer per branch and question, no pooling. "
        "Novel candidates exclude training matches after scope normalization, literal erasure, "
        "and normalized prompt overlap. Finite input checks cannot prove algorithmic novelty.",
        seal=stamp, manifest=frozen["manifest"], vectors=suite_digest, judgments=logs,
        pyodide="0.27.7", attempts=1, complexity_checked=False, distinct_judgments=len(details), models={},
    )
    for tag, outputs in frozen["answers"].items():
        rows = [dict(details[i, item["answer"]], diag=item["diag"]) for i, item in enumerate(outputs)]
        result = measure(cases, rows, screen)
        summary["models"][tag] = result
        print("model", tag, result, flush=True)
    check(verify(label, cases, info, tags)[0] == stamp, "seal changed during judgment")
    if audit:
        check(load(report) == summary, "aggregate drift")
        print("audited", digest(report), flush=True)
    else:
        print("report", once(report, summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "audit", "all", "inspect"))
    parser.add_argument("label")
    parser.add_argument("tags", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(len(set(args.tags)) == len(args.tags), "duplicate models")
    train, info, partitions = teaching()
    cases = partition(train, partitions)
    print("development", Counter(c.group for c in cases), flush=True)
    if args.step in ("seal", "all"):
        seal(args.label, cases, info, args.tags)
    if args.step in ("judge", "audit", "all"):
        judge(args.label, train, cases, info, args.tags, audit=args.step == "audit")


if __name__ == "__main__":
    main()

