"""Calibration inputs and paired, offline interventions from verified teaching programs only."""

import ast
import json
from collections import Counter, defaultdict
from random import Random

import torch

from . import compositional_stage_course as dag
from . import compositional_trajectory_windows as window
from . import graph_lessons as graph
from . import sequence_curriculum as seq
from . import structured_lessons as structured
from .compositional_trajectory_run import ROOT, STORE, check
from .compositional_trajectory_transfer import isolated
from .continual import digest
from .induction_eval import commit
from .program_actions import Invalid, encode
from .program_actions_run import hashed, snapshot
from .program_provenance import Provenance, fingerprint, structural

EXPERIMENT = STORE / "typed_actions_interventions.json"
DEV_SEED = 29001
SIGNAL_SEED = 79003
REMOVED = ("graph_spanning", "structured_assignment")
EVIDENCE_COUNT = 24


def family_examples(rows):
    """Index only entries from the supplied fit partition. Values never enter generation."""
    windows = {window.teaching_source(t): t for t in window.split(False)}
    stages = {dag.training_source(t): t for t in dag.split(False)}
    seen = set()
    for _, source, family in rows:
        if source in seen:
            continue
        seen.add(source)
        if source in windows:
            yield source, window.vectors(windows[source], 3271)
        elif source in stages:
            yield source, dag.examples(stages[source])
        elif family in seq._STEMS:
            check(not seq._TASKS[source].held_out, "unverified sequence")
            yield source, seq.examples(source)
        elif family in graph._FAMILIES:
            yield source, graph.examples(source)
        elif family in structured._FAMILIES:
            yield source, structured.examples(source)


def distort(q):
    """Independent teaching corruption: clause rotation and common wording substitutions."""
    pieces = [x for x in q.split("。") if x]
    if len(pieces) >= 3:
        pieces = pieces[1:-1] + [pieces[0], pieces[-1]]
    new = "。".join(pieces) + "。"
    for raw, replacement in (
        ("非空", "至少有一项的"),
        ("整数数组", "整数表"),
        ("整数序列", "数列"),
        ("连续", "相连"),
        ("区间", "片段"),
        ("所有", "全部"),
        ("至多", "最多"),
        ("至少", "最少"),
        ("最大", "最高"),
        ("最小", "最低"),
        ("返回", "求出"),
        ("取值", "数值"),
        ("不同", "不相同"),
        ("下标", "位置"),
        ("给定", "提供"),
    ):
        new = new.replace(raw, replacement)
    return "请实现函数。" + new


def development(rows):
    """Selected within-course programs plus two entire additional graph/optimization families."""
    rng = Random(DEV_SEED)
    pool = defaultdict(lambda: defaultdict(list))
    for q, s, f in rows:
        pool[f][s].append(q)
    unseen = set()
    dev = []
    for family in (
        *REMOVED,
        "monotone_windows",
        "dag_reduction",
        "seq_embed",
        "graph_tree",
    ):
        group = pool[family]
        if family in REMOVED:
            unseen.update(group)
        for s in rng.sample(list(group), 4):
            unseen.add(s)
            q = rng.choice(group[s])
            dev.append((distort(q) if family not in REMOVED else q, s, family))
    labels = {structural(s) for s in unseen}
    fit = {s for s in {s for _, s, _ in rows} if structural(s) not in labels}
    train = [x for x in rows if x[1] in fit]
    check(
        len(dev) == 24
        and not {q for q, _, _ in dev}.intersection(q for q, _, _ in train),
        "leaked pilot",
    )
    return train, dev


def mutate(source, index, rng):
    tree = ast.parse(source)
    fn = tree.body[0]
    args = [x.arg for x in fn.args.args]
    if len(args) < 2 or any(isinstance(n, ast.While) for n in ast.walk(tree)):
        return None
    if index % 4 == 0:
        # A valid program body wired to the wrong argument order.
        fn.args.args[0], fn.args.args[1] = fn.args.args[1], fn.args.args[0]
    elif index % 4 == 1:
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
        ]
        if not nodes:
            return None
        sub = rng.choice(nodes)
        sub.value.id = rng.choice([a for a in args if a != sub.value.id])
    elif index % 4 == 2:
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Subscript)
            and isinstance(n.slice, ast.Name)
            and n.slice.id != args[0]
        ]
        if not nodes:
            return None
        rng.choice(nodes).slice.id = args[0]
    else:
        nodes = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Compare)
            and len(n.ops) == 1
            and isinstance(
                n.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            )
        ]
        if not nodes:
            return None
        chosen = rng.choice(nodes)
        chosen.ops[0] = ast.NotEq() if isinstance(chosen.ops[0], ast.Eq) else ast.Eq()
    return ast.unparse(tree)


def pairs(fit):
    rng = Random(SIGNAL_SEED)
    pool = {s: q for q, s, f in fit if f == "dag_reduction" or f in seq._STEMS}
    candidates = list(pool)
    rng.shuffle(candidates)
    result = []
    for raw in candidates:
        try:
            code = encode(raw)[0]
        except Invalid:
            continue
        candidate = mutate(code, len(result), rng)
        if candidate and candidate != code:
            result.append((pool[raw], raw, code, candidate))
            if len(result) == EVIDENCE_COUNT:
                return result
    raise ValueError("insufficient intervention pairs")


def design(fit):
    choices = pairs(fit)
    wanted = {s for _, s, _, _ in choices}
    tests = dict(family_examples([row for row in fit if row[1] in wanted]))
    submissions, problems = [], []
    for i, (q, source, code, changed) in enumerate(choices):
        for role, txt in (("original", code), ("changed", changed)):
            submissions.append({"question_sha256": fingerprint(q), "answer": txt})
            problems.append((q, q, tests[source], {"index": i, "role": role}))
    stamp = hashed([submissions, problems])
    return stamp, submissions, problems


def evidence(fit):
    stamp, submissions, problems = design(fit)
    data = json.loads(EXPERIMENT.read_text(encoding="utf8"))
    check(
        data["stamp"] == stamp
        and data["source"] == digest(ROOT / "typed_actions_course.py"),
        "signal changed",
    )
    for row, item, (_, _, tests, meta) in zip(
        data["results"], submissions, problems, strict=True
    ):
        check(all(row[k] == v for k, v in {**item, **meta}.items()), "mutation changed")
        check(
            row["total"] == len(tests)
            and row["submission"] == fingerprint(item["answer"]),
            "vector drift",
        )
        if row["role"] == "original":
            check(row["status"] == "small_cases_passed", "training program failed")
    return data["results"], problems


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _, rows, _ = snapshot()
    fit, _ = development(rows)
    if not EXPERIMENT.exists():
        stamp, submissions, problems = design(fit)
        print("calibration", len(submissions), stamp, flush=True)
        results = isolated(submissions, problems, Provenance(fit), stamp)
        commit(
            EXPERIMENT,
            {
                "stamp": stamp,
                "source": digest(ROOT / "typed_actions_course.py"),
                "results": results,
            },
        )
    logged, _ = evidence(fit)
    print(
        "verified",
        Counter(r["status"] for r in logged if r["role"] == "changed"),
        flush=True,
    )


if __name__ == "__main__":
    main()
