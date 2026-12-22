"""Fit, seal, isolate and audit one autoregressive AST policy on all suites."""

import argparse
import json
from collections import Counter, defaultdict
from random import Random

import torch

from . import compositional_trajectory_windows as windows
from . import graph_lessons as graph
from . import sequence_curriculum as seq
from . import transfer_code_run as transfer
from .compositional_trajectory_run import ROOT, STORE, check
from .compositional_trajectory_transfer import isolated, records
from .compositional_trajectory_validate import verified as windows_ok
from .compositional_trajectory_verify import verified as dag_ok
from .construct_eval import clean
from .continual import digest
from .induction_eval import commit
from .induction_evidence import facts
from .program_actions import Invalid, encode
from .program_actions_model import generate, train
from .program_provenance import Provenance, fingerprint, known, structural

MODEL = STORE / "program_actions.pt"
SEAL = STORE / "program_actions_sealed.json"
RECEIPT = STORE / "program_actions_receipt.json"
DETAIL = STORE / "program_actions_details.json"
REPORT = ROOT / "results/program_actions.json"
PILOT = ROOT / "results/program_actions_pilot.json"
FILES = (
    *transfer.FILES_USED,
    "induction_interface.py",
    "program_actions.py",
    "program_actions_model.py",
    "program_actions_run.py",
    "program_actions_fresh.py",
    "program_actions_new_cases.py",
)
SEEDS = {
    "pilot": 114,
    "challenge": 1729,
    "fresh": 81293,
    "graph": 38293,
    "window": 9183,
    "window_cases": 37629,
    "transfer_wording": transfer.SEEDS["wording"],
    "transfer_cases": transfer.SEEDS["examples"],
}
FAMILIES = ("graph_schedule", "graph_spread")
SUITES = {
    "challenge": (20, 1373),
    "fresh": (8, 256),
    "whole_family": (16, 416),
    "sequence_transfer": (32, 768),
    "graph_transfer": (8, 208),
    "original_wording": (12, 432),
    "rewritten": (12, 432),
}
WIDTH = 7


def hashed(items):
    return fingerprint(json.dumps(items, ensure_ascii=False))


def pilot():
    """This internal simulation only sees historical sequence teaching rows."""
    pool, dev = [], defaultdict(list)
    for q, s, f in seq.samples(False):
        task = seq._TASKS[s]
        bit = int(f in ("seq_chain", "seq_align"))
        if task.rule == 1 + 2 * bit or task.score == 2 * bit:
            dev[s].append(q)
        else:
            pool.append((q, s, f))
    check({s for _, s, _ in pool}.isdisjoint(dev), "pilot overlap")
    rng = Random(SEEDS["pilot"])
    prompts = [rng.choice(options) for options in dev.values()]
    model, stats = train(pool)
    report = {
        "protocol": "Development on teaching data only. Greedy ablation, greedy text and search. "
        "Exact canonical AST reconstruction, no execution.",
        "training": stats,
        "held": len(dev),
        "prompts": hashed(prompts),
        "fit": hashed(pool),
        "seed": SEEDS["pilot"],
        "trials": {},
    }
    for name, conditioned, width in (
        ("no_text", False, 1),
        ("greedy", True, 1),
        ("search", True, WIDTH),
    ):
        outputs = generate(model, prompts, width=width, conditioned=conditioned)
        totals = Counter()
        groups = defaultdict(Counter)
        for src, output in zip(dev, outputs, strict=True):
            answer = output["answer"]
            group = seq._TASKS[src].family
            row = {
                "questions": 1,
                "exact": int(encode(src)[0] == answer),
                "static": int(clean(answer)),
            }
            groups[group].update(row)
            totals.update(row)
        report["trials"][name] = {"width": width, "totals": totals, "by_family": groups}
        print(name, totals, flush=True)
    print("pilot", commit(PILOT, report), flush=True)


def training(full):
    transfer_rows = transfer.training(full)
    removed = {structural(src) for src in {s for _, s, f in full if f in FAMILIES}}
    keep = {s for _, s, f in transfer_rows if f not in FAMILIES}
    remaining = {s for s in keep if structural(s) not in removed}
    rows = [r for r in transfer_rows if r[1] in remaining]
    check(
        len(removed) == 64 and len(transfer_rows) - len(rows) == 256,
        "whole-family split",
    )
    check(not any(f in FAMILIES for _, _, f in rows), "family leakage")
    return rows


def snapshot():
    full = records(list(known("n1_duplex")))
    rows = training(full)
    info = {
        "files": {p: digest(ROOT / p) for p in FILES},
        "historical_and_courses": hashed(full),
        "dag": dag_ok()["stream"],
        "windows": windows_ok()["stream"],
        "training": hashed(rows),
        "full_prompts": len(full),
        "full_programs": len({s for _, s, _ in full}),
        "fit_prompts": len(rows),
        "fit_programs": len({s for _, s, _ in rows}),
        "excluded_families": list(FAMILIES),
        "seeds": SEEDS,
        "width": WIDTH,
    }
    return full, rows, info


def rewrite(spec):
    """A separately authored phrasing for unseen bound/output pairs."""
    measure = (
        "区间内取值去重后的大小",
        "删去每个值第一次出现的位置后还剩几项",
        "区间内有多少种数出现了两遍或更多遍",
        "段内各数绝对值的总和",
        "这段中数值为零的位置数",
        "这段里除以二余一的数目",
    )[spec.metric]
    limit = ("k", "k+1", "1", "2")[spec.bound]
    sign = "不小于" if spec.lower else "不大于"
    edge = "最短" if spec.lower else "最长"
    goal = (
        f"留下的区间中{edge}的一段有多少项",
        "留下的区间总数",
        "把每个留下的区间的长度累加起来的和",
        f"长度并列{edge}的区间有几个",
    )[spec.output]
    args = "a,k" if spec.bound < 2 else "a"
    extra = "，k是正整数" if spec.bound < 2 else ""
    return (
        f"写函数solve({args})，a是一列整数{extra}。把所有左右端点不同的选法分开算，"
        f"每种选法取连续的一段，允许只含一项。以{measure}为指标，只保留指标{sign}{limit}的区间。"
        f"请返回{goal}。没留下任何区间就返回0，时间须为线性。"
    )


def groups():
    """Build only public prompts and factor IDs. No candidate is given a suite ID."""
    from .code_challenge import TASKS, prompt
    from .program_actions_fresh import PROMPTS
    from .unseen_challenge import TASKS as HELD

    transfer_groups = transfer.tasks()
    rng = Random(SEEDS["graph"])
    held = [
        (rng.choice(graph._FAMILIES[f][0](*spec)), (f, spec))
        for f, spec, reserve in graph._specs()
        if reserve and f in FAMILIES
    ]
    # Two distinct polarity settings per metric, balanced across all four limits.
    specs = [t for t in windows.split(True) if t.bound == (2 * t.metric + t.lower) % 4]
    rng = Random(SEEDS["window"])
    tasks = {
        "challenge": [(prompt(q), None) for q in (*TASKS, *HELD)],
        "fresh": [(q, i) for i, q in enumerate(PROMPTS)],
        "whole_family": held,
        "sequence_transfer": transfer_groups["sequence_transfer"],
        "graph_transfer": transfer_groups["graph_transfer"],
        "original_wording": [(rng.choice(windows.descriptions(t)), t) for t in specs],
        "rewritten": [(rewrite(t), t) for t in specs],
    }
    check(tuple(tasks) == tuple(SUITES), "changed suites")
    check(all(len(tasks[name]) == n for name, (n, _) in SUITES.items()), "suite drift")
    check(
        len({q for suite in tasks.values() for q, _ in suite})
        == sum(n for n, _ in SUITES.values()),
        "duplicate prompt",
    )
    return tasks


def fit(rows, info):
    print("verified", len(rows), "prompts", flush=True)
    model, stats = train(rows)
    tmp = MODEL.with_suffix(".pending")
    torch.save({"model": model, "info": info, "stats": stats}, tmp)
    tmp.replace(MODEL)
    print("fit", stats, digest(MODEL), flush=True)


def load(info):
    saved = torch.load(MODEL, map_location="cpu", weights_only=True)
    check(saved["info"] == info, "manifest changed")
    return saved


def submissions(model, tasks):
    frozen = {}
    for name, suite in tasks.items():
        texts = [q for q, _ in suite]
        frozen[name] = list(generate(model, texts, width=WIDTH))
        print("generated", name, len(texts), flush=True)
    return frozen


def seal(info):
    if SEAL.exists() or RECEIPT.exists():
        raise FileExistsError("already sealed")
    stamp = digest(MODEL)
    saved = load(info)
    frozen = submissions(saved["model"], groups())
    check(stamp == digest(MODEL), "checkpoint drift")
    seal_hash = commit(
        SEAL,
        {
            "checkpoint": stamp,
            "info": info,
            "architecture": saved["stats"],
            "frozen": frozen,
        },
    )
    commit(RECEIPT, {"seal": seal_hash, "checkpoint": stamp})
    print("sealed", seal_hash, flush=True)


class ScopeScreen(Provenance):
    """Extend the union screen to lexical shadowing, preserving original flags."""

    def __init__(self, full):
        super().__init__(full)
        self.normalized = set()
        for source in {s for _, s, _ in full}:
            try:
                self.normalized.add(encode(source)[0])
            except Invalid:
                # Original lexical and structural screening still covers unsupported programs.
                continue

    def check(self, question, prompt, program):
        result = super().check(question, prompt, program)
        try:
            normalized = encode(program)[0] if program else None
        except (SyntaxError, Invalid, RecursionError):
            normalized = None
        result["scoped_match"] = normalized in self.normalized
        result["overlap"] |= result["scoped_match"]
        return result


def validate(data, info, tasks, saved, checkpoint):
    check(
        saved["info"] == info == data["info"]
        and data["architecture"] == saved["stats"],
        "training drift",
    )
    check(
        data["checkpoint"] == checkpoint and tuple(data["frozen"]) == tuple(SUITES),
        "wrong model or suites",
    )
    for name, branch in data["frozen"].items():
        check(
            [item["question_sha256"] for item in branch]
            == [fingerprint(q) for q, _ in tasks[name]],
            "changed prompts",
        )
        check(
            all(set(item) == {"question_sha256", "answer", "diag"} for item in branch),
            "extra submission fields",
        )


def suite(name, tasks, sources):
    if name == "challenge":
        from .induction_eval import cases

        return cases(sources)[:20]
    result = []
    for i, (question, task) in enumerate(tasks[name]):
        if name == "fresh":
            from .program_actions_new_cases import vectors as fresh_cases

            vectors = fresh_cases(task, SEEDS["fresh"])
        elif name in ("original_wording", "rewritten"):
            vectors = windows.vectors(task, SEEDS["window_cases"])
        else:
            vectors = transfer.vectors(name, task)
        extra = {"group": name, "index": i}
        if name == "whole_family":
            extra.update(family=task[0])
        result.append((question, question, vectors, extra))
    return result


def reviewed(name, submissions, problems, rows, screen, controls):
    from .induction_audit import family

    for item, (question, prompt, tests, extra), row in zip(
        submissions, problems, rows, strict=True
    ):
        check(
            all(row[k] == v for k, v in {**item, **extra}.items()),
            "sealed submission changed",
        )
        check(
            row["question_sha256"] == fingerprint(prompt)
            and row["total"] == len(tests),
            "wrong task",
        )
        check(
            row["origin"] == screen.check(question, prompt, item["answer"]),
            "changed provenance",
        )
        check(row["static"] == clean(item["answer"]), "changed static check")
    report = facts(rows, *SUITES[name])
    report.update(
        same_question=sum(r["origin"]["same_question"] for r in rows),
        scoped_training_match=sum(r["origin"]["scoped_match"] for r in rows),
        nonempty=sum(bool(r["answer"]) for r in rows),
        static_clean=sum(r["static"] for r in rows),
        unseen_literal_erased_shapes=sum(
            bool(r["answer"]) and family(r["answer"]) not in controls for r in rows
        ),
        independent_new_shape=sum(
            r["status"] == "small_cases_passed"
            and not r["origin"]["overlap"]
            and family(r["answer"]) not in controls
            for r in rows
        ),
        runtime_errors=Counter(
            r.get("counterexample", {}).get("observed", {}).get("error", "unknown")
            for r in rows
            if r["status"] == "runtime"
        ),
    )
    if name == "whole_family":
        report["by_family"] = {
            f: facts([r for r in rows if r["family"] == f], 8, 208) for f in FAMILIES
        }
    return report


def judge(full, info, audit=False):
    from .induction_audit import family

    stamp = digest(SEAL)
    check(
        json.loads(RECEIPT.read_text(encoding="utf8"))
        == {"seal": stamp, "checkpoint": digest(MODEL)},
        "sealed artifacts changed",
    )
    frozen = json.loads(SEAL.read_text(encoding="utf8"))
    saved = load(info)
    tasks = groups()
    validate(frozen, info, tasks, saved, digest(MODEL))
    if audit:
        check(
            submissions(saved["model"], tasks) == frozen["frozen"],
            "predictions not reproducible",
        )
    del saved
    # Only after verifying the complete immutable prediction set may vectors be requested.
    screen = ScopeScreen(full)
    sources = {s for _, s, _ in full}
    controls = {family(s) for s in sources | screen.normalized}
    check(None not in controls, "training normalization")
    detail = (
        json.loads(DETAIL.read_text(encoding="utf8"))
        if audit or DETAIL.exists()
        else {"seal": stamp, "suites": {}}
    )
    check(detail["seal"] == stamp, "stale verdicts")
    report = {
        "protocol": "One frozen policy and one submission per problem. Fixed challenge is a "
        "reused regression. No pooling. Full pre-exclusion corpus screened.",
        "attempts": 1,
        "pyodide": "0.27.7",
        "complexity_checked": False,
        "training": info,
        "architecture": frozen["architecture"],
        "seal": stamp,
        "checkpoint": frozen["checkpoint"],
        "scoped_programs_screened": len(screen.normalized),
        "suites": {},
    }
    for name, branch in frozen["frozen"].items():
        problems = suite(name, tasks, sources)
        check(
            digest(SEAL) == stamp and digest(MODEL) == frozen["checkpoint"],
            "artifact drift",
        )
        if name not in detail["suites"] and not audit:
            detail["suites"][name] = isolated(branch, problems, screen, stamp)
            commit(DETAIL, detail)
        scores = reviewed(
            name, branch, problems, detail["suites"][name], screen, controls
        )
        report["suites"][name] = scores
        print(
            name,
            "independent",
            scores["independent_pass_upper_bound"],
            "samples",
            scores["samples_passed"],
            flush=True,
        )
    check(tuple(detail["suites"]) == tuple(SUITES), "unexpected verdicts")
    pairs = list(
        zip(
            detail["suites"]["original_wording"],
            detail["suites"]["rewritten"],
            strict=True,
        )
    )
    report["wording_pairs"] = {
        "same_answer": sum(a["answer"] == b["answer"] for a, b in pairs),
        "both_passed": sum(
            a["status"] == b["status"] == "small_cases_passed" for a, b in pairs
        ),
        "both_independent": sum(
            a["status"] == b["status"] == "small_cases_passed"
            and not a["origin"]["overlap"]
            and not b["origin"]["overlap"]
            for a, b in pairs
        ),
    }
    check(
        digest(SEAL) == stamp and digest(MODEL) == frozen["checkpoint"],
        "changed during evaluation",
    )
    report["details"] = digest(DETAIL)
    if audit:
        check(
            report == json.loads(REPORT.read_text(encoding="utf8")),
            "published result drift",
        )
        print("audited", digest(REPORT), flush=True)
    else:
        print("report", commit(REPORT, report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--step",
        choices=("pilot", "fit", "seal", "judge", "audit", "all"),
        default="all",
    )
    step = parser.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if step in ("pilot", "fit", "seal", "all") and SEAL.exists():
        raise FileExistsError("predictions already sealed, use judge or audit")
    if step == "pilot":
        pilot()
        return
    full, rows, info = snapshot()
    if step in ("fit", "all"):
        fit(rows, info)
    if step in ("seal", "all"):
        seal(info)
    if step in ("judge", "audit", "all"):
        judge(full, info, step == "audit")


if __name__ == "__main__":
    main()
