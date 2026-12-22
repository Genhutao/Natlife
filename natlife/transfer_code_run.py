"""Training-only pilot and sealed cross-algorithm / original challenge evaluation."""

import argparse
import json
from collections import defaultdict
from itertools import product
from random import Random

import torch

from . import graph_lessons as graph
from . import sequence_curriculum as seq
from .compositional_trajectory_run import FILES, ROOT, STORE, check, summary
from .compositional_trajectory_transfer import isolated, records
from .compositional_trajectory_validate import verified as windows_ok
from .compositional_trajectory_verify import verified as dag_ok
from .construct_eval import clean
from .continual import digest
from .induction_eval import commit
from .program_provenance import Provenance, fingerprint, known, structural
from .transfer_code import generate, train

MODEL = STORE / "transfer_code.pt"
SEAL = STORE / "transfer_code_sealed.json"
DETAIL = STORE / "transfer_code_details.json"
REPORT = ROOT / "results/transfer_code.json"
PILOT = ROOT / "results/transfer_code_pilot.json"
ARMS = ("local", "shared")
FILES_USED = (
    *FILES,
    "transfer_code.py",
    "transfer_code_run.py",
    "compositional_trajectory_transfer.py",
    "compositional_trajectory_validate.py",
    "compositional_trajectory_windows.py",
    "sequence_curriculum.py",
    "graph_lessons.py",
    "construct_flow.py",
)
SEEDS = dict(challenge=1729, wording=9833, examples=3727, pilot=114)
GRAPH_MASK = {"graph_route": ("count", "sum"), "graph_tree": ("scores", "best")}
SUITES = {
    "challenge": (20, 1373),
    "sequence_transfer": (32, 768),
    "graph_transfer": (8, 208),
    "sequence_control": (8, 192),
    "graph_control": (8, 208),
}


def withheld(task):
    if task.family in ("seq_chain", "seq_align"):
        return task.rule in (0, 1) or task.score in (4, 0)
    return task.rule in (2, 3) or task.score in (1, 2)


def training(rows):
    """Remove complete factors, not selected statements or one paraphrase."""
    excluded = {
        graph._FAMILIES[f][1](*spec)
        for f, spec, held in graph._specs()
        if not held and spec[-1] in GRAPH_MASK.get(f, ())
    }
    for _, src, f in rows:
        if f in seq._STEMS:
            task = seq._TASKS[src]
            check(task.family == f and not task.held_out, "invalid sequence training split")
            if withheld(task):
                excluded.add(src)
    kept = [row for row in rows if row[1] not in excluded]
    check(len(excluded) == 120 and len(rows) - len(kept) == 480, "unexpected exclusions")
    return kept


def tasks():
    """Generate only descriptions and factor IDs here, never evaluation programs."""
    rng = Random(SEEDS["wording"])
    groups = defaultdict(list)
    for args in product(seq._STEMS, range(5), range(5), ("max", "min")):
        task = seq._Task(*args)
        if task.held_out:
            name = "sequence_transfer" if withheld(task) else "sequence_control"
            groups[name].append((rng.choice(tuple(seq._questions(task))), task))
    for f, spec, held in graph._specs():
        if f in GRAPH_MASK and held:
            name = "graph_transfer" if spec[-1] in GRAPH_MASK[f] else "graph_control"
            groups[name].append((rng.choice(graph._FAMILIES[f][0](*spec)), (f, spec)))
    return groups


def texts():
    from .induction_eval import public_statements

    groups = tasks()
    questions = {"challenge": public_statements()[:20]}
    for name, items in groups.items():
        questions[name] = [q for q, _ in items]
    for name, (n, _) in SUITES.items():
        check(len(set(questions[name])) == len(questions[name]) == n, "suite size drift")
    return questions


def vectors(name, task):
    seed = SEEDS["examples"]
    if name.startswith("sequence"):
        opt = min if task.goal == "min" else max
        if task.text:
            return [
                ([s, t, w], opt(seq._string_totals(task, s, t, w), default=0))
                for s, t, w in seq._string_cases(Random(seed))
            ]
        return [
            (
                [a, w, k] if task.family == "seq_path" else [a, w],
                opt(seq._number_totals(task, a, w, k), default=0),
            )
            for a, w, k in seq._number_cases(Random(seed))
        ]
    f, spec = task
    _, _, examples, reference, _ = graph._FAMILIES[f]
    return [(args, reference(spec, *args)) for args in examples(Random(seed))]


def pilot():
    """Use only the historical sequence training partition for development."""
    pool, dev = [], defaultdict(list)
    for q, s, f in seq.samples(False):
        t = seq._TASKS[s]
        a = int(f in ("seq_chain", "seq_align"))
        if t.rule == 1 + 2 * a or t.score == 2 * a:
            dev[s].append(q)
        else:
            pool.append((q, s, f))
    rng = Random(SEEDS["pilot"])
    prompts = [rng.choice(options) for options in dev.values()]
    report = dict(
        metric="Alpha-normalized AST reconstruction on training-only simulated holdout. No execution.",
        training_prompts=len(pool),
        held=len(dev),
        seed=SEEDS["pilot"],
        trials={},
    )
    for width in (0, 6, 8):
        model, _ = train(pool, width=width)
        counts = dict.fromkeys(ARMS, 0)
        for target, branches in zip(dev, generate(model, prompts), strict=True):
            for key, item in branches.items():
                counts[key] += int(structural(item["answer"]) == structural(target))
        report["trials"]["counts" if not width else f"presence_{width}"] = counts
        print(width, counts, flush=True)
    commit(PILOT, report)


def snapshot():
    full = records(list(known("n1_duplex")))
    rows = training(full)
    info = dict(
        files={name: digest(ROOT / name) for name in FILES_USED},
        seeds=SEEDS,
        dag=dag_ok()["stream"],
        windows=windows_ok()["stream"],
        full_hash=fingerprint(json.dumps(full, ensure_ascii=False)),
        fit_hash=fingerprint(json.dumps(rows, ensure_ascii=False)),
        fit_statements=len(rows),
        full_statements=len(full),
        fit_programs=len({s for _, s, _ in rows}),
        full_programs=len({s for _, s, _ in full}),
    )
    return full, rows, info


def fit(rows, info):
    model, stats = train(rows)
    tmp = MODEL.with_suffix(".pending")
    torch.save(dict(model=model, stats=stats, info=info), tmp)
    tmp.replace(MODEL)
    print("trained", stats, flush=True)


def load(info):
    saved = torch.load(MODEL, weights_only=True, map_location="cpu")
    check(saved["info"] == info, "changed inputs")
    return saved


def seal(info):
    stamp = digest(MODEL)
    saved = load(info)
    questions = texts()
    frozen = {name: list(generate(saved["model"], questions[name])) for name in SUITES}
    check(stamp == digest(MODEL), "changed checkpoint")
    data = dict(checkpoint=stamp, info=info, stats=saved["stats"], frozen=frozen)
    print("sealed", commit(SEAL, data), flush=True)


def compare(branches, problems, screen, controls, stamp, name, cache, audit):
    unique = {}
    for i, (item, problem) in enumerate(zip(branches, problems, strict=True)):
        check(tuple(item) == ARMS, "changed arms")
        for output in item.values():
            check(output["question_sha256"] == fingerprint(problem[1]), "prompt changed")
            unique[i, output["answer"]] = (output, problem)
    if name not in cache and not audit:
        outputs, suite = zip(*unique.values(), strict=True)
        cache[name] = isolated(outputs, suite, screen, stamp)
        commit(DETAIL, cache)
    observed = {}
    for (i, answer), row in zip(unique, cache[name], strict=True):
        q, prompt, tests, extra = problems[i]
        check(
            row["answer"] == answer
            and row["submission"] == fingerprint(answer)
            and row["total"] == len(tests)
            and row["question_sha256"] == fingerprint(prompt)
            and row["origin"] == screen.check(q, prompt, answer)
            and row["static"] == clean(answer)
            and all(row[k] == v for k, v in extra.items()),
            "verdict or provenance drift",
        )
        observed[i, answer] = row
    stats = {}
    for arm in ARMS:
        rows = [dict(observed[i, b[arm]["answer"]], diag=b[arm]["diag"]) for i, b in enumerate(branches)]
        scores = summary(rows, *SUITES[name], controls)
        scores["imported_expressions"] = sum(r["diag"]["transfers"] for r in rows)
        scores["programs_with_import"] = sum(r["diag"]["transfers"] > 0 for r in rows)
        scores["imports_passed"] = sum(
            r["diag"]["transfers"] > 0
            and r["status"] == "small_cases_passed"
            and not r["origin"]["overlap"]
            for r in rows
        )
        stats[arm] = scores
        print(name, arm, scores["independent_pass_upper_bound"], scores["samples_passed"], flush=True)
    return dict(changed=len(unique) - len(branches), arms=stats)


def judge(full, info, audit=False):
    from .induction_audit import family
    from .induction_eval import cases

    stamp = digest(SEAL)
    data = json.loads(SEAL.read_text(encoding="utf8"))
    check(data["info"] == info and load(info)["stats"] == data["stats"], "training changed")
    check(digest(MODEL) == data["checkpoint"] and tuple(data["frozen"]) == tuple(SUITES), "bad seal")
    questions = texts()
    for name, branch in data["frozen"].items():
        for row, q in zip(branch, questions[name], strict=True):
            check(tuple(row) == ARMS, "wrong branches")
            check(all(t["question_sha256"] == fingerprint(q) for t in row.values()), "prompt changed")
    # All source and question checks precede access to the evaluation vectors.
    screen = Provenance(full)
    sources = {s for _, s, _ in full}
    controls = {family(s) for s in sources}
    check(None not in controls, "invalid training shape")
    suites = {"challenge": cases(sources)[:20]}
    for name, entries in tasks().items():
        suites[name] = [
            (q, q, vectors(name, spec), dict(group=name, index=i)) for i, (q, spec) in enumerate(entries)
        ]
    cache = (
        json.loads(DETAIL.read_text(encoding="utf8")) if audit or DETAIL.exists() else dict(seal=stamp)
    )
    check(cache["seal"] == stamp, "stale verdicts")
    report = dict(
        protocol="One frozen answer per arm. No pooling. Screen against the full pre-exclusion corpus.",
        pyodide="0.27.7",
        attempts=1,
        complexity_checked=False,
        seal=stamp,
        checkpoint=data["checkpoint"],
        training=info,
        architecture=data["stats"],
        suites={},
    )
    for name, branches in data["frozen"].items():
        report["suites"][name] = compare(
            branches, suites[name], screen, controls, stamp, name, cache, audit
        )
    check(digest(SEAL) == stamp and digest(MODEL) == data["checkpoint"], "artifact drift")
    if audit and REPORT.exists():
        check(report == json.loads(REPORT.read_text(encoding="utf8")), "published report drift")
    print("report", commit(REPORT, report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step", choices=["pilot", "all", "fit", "seal", "judge", "audit"], default="all"
    )
    step = parser.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if step == "pilot":
        pilot()
        return
    if step in ("all", "fit", "seal") and SEAL.exists():
        raise FileExistsError("already sealed, use --step judge or --step audit")
    full, rows, info = snapshot()
    if step in ("all", "fit"):
        fit(rows, info)
    if step in ("all", "seal"):
        seal(info)
    if step in ("all", "judge", "audit"):
        judge(full, info, step == "audit")


if __name__ == "__main__":
    main()
