"""One program per reader and item, sealed before offline WebAssembly judgement.

Neither trained reader receives a group, a setting label, test inputs, expected
outputs, other submissions, or execution feedback. The groups are used only
for reporting. The original snapshot has no bounded-walk operator and is
evaluated separately on its original DAG domain.
"""

import argparse
from collections import Counter
from pathlib import Path

import torch

from . import program_general_run as protocol
from .continual import digest
from .program_general import Generator
from .program_general_course import AXES
from .program_general_fit import save_new, setup, training_data
from .program_paired_fit import teaching
from .program_semantic_fit import RESULTS, ROOT, STORE, check, stamped
from .program_shift_course import records
from .program_shift_eval import groups, vector_bank
from .program_shift_fit import MODEL, PAIRED, PRIOR, old, sources
from .program_shift_fit import REPORT as FIT
from .program_shift_lessons import lessons

BLIND_SHA = "0d25b00ea01f3d0d699584dd0362161a62ab7a328be16bdfd3c051e93239dfea"
EVAL_SHA = "3daac537f0d42aeabab63663a054b3f4c48dcd019b4d602d61b962540b7a7f14"
SEAL = STORE / "program_shift_seal.json"
RECEIPT = STORE / "program_shift_receipt.json"
REPORT = RESULTS / "program_shift_execution.json"


def group_data():
    labels, texts, bounds = [], [], {}
    for name, fields, items in groups():
        check(len(fields) == len(items) and name not in bounds, "item alignment")
        bounds[name] = (len(labels), len(labels) + len(fields))
        labels.extend(fields)
        texts.extend(items)
    check(len(set(texts)) == len(texts), "duplicate prompt")
    check(not set(labels).intersection(dict(records())), "training assignment")
    check(all(f[0] in (1, 2) and f[2] and f[4] for f in labels), "weak transfer")
    return labels, texts, bounds


def metadata(engine):
    labels, texts, bounds = group_data()
    prior = protocol.manifest(texts, engine)
    fit = protocol.load(FIT)
    check(
        fit["weights"] == digest(MODEL)
        and fit["source"] == sources()
        and fit["parent"] == digest(PAIRED)
        and fit["parent_fit"] == digest(PRIOR),
        "fit drift",
    )
    check(
        digest(ROOT / "program_shift_blind.py") == BLIND_SHA
        and digest(ROOT / "program_shift_eval.py") == EVAL_SHA,
        "held-out text or case generator drift",
    )
    return dict(
        pyodide=prior["pyodide"],
        judge={k: prior["source"][k] for k in protocol.EXTRA},
        execution=digest(Path(__file__)),
        training=digest(FIT),
        weights=fit["weights"],
        baseline=fit["parent"],
        labels=stamped(labels),
        texts=stamped(texts),
        partitions=stamped(bounds),
        independent_author=BLIND_SHA,
        walk_protocol=EVAL_SHA,
    )


def screen(texts):
    check(
        protocol.load(FIT)["text"] == stamped(lessons())
        and protocol.load(FIT)["program_sha256"] == stamped(list(records())),
        "teaching drift",
    )
    base, local, whole = training_data()
    check(stamped((base, local, whole)) == protocol.load(protocol.FIT)["data"], "parent lessons")
    mapping = dict(records())
    rows = [(q, mapping[protocol.lesson_key(f)], "complete") for q, f in whole]
    # Isolated language examples have no program targets. Attach an
    # already-screened program to include their text in the common screen.
    rows.extend((q, base[0][1], "single") for q, f in [*local, *teaching(), *lessons()])
    rows.extend(("", s, "elementary") for f, s in records())
    origin = protocol.TrainingScreen(rows)
    check(not any(origin.check(q, q, "")["overlap"] for q in texts), "prompt overlap")
    return origin


def generate(texts):
    previous = old()
    package = torch.load(MODEL, weights_only=True, map_location="cpu")
    models = {
        "paired": Generator(previous),
        "paired_with_graph": Generator(dict(local=package["control"], aligned=package["aligned"])),
        "shift": Generator(package),
    }
    outputs = {}
    for branch, model in models.items():
        values = []
        for text in texts:
            program, fields = model.generate(text)
            values.append(
                dict(question_sha256=protocol.fingerprint(text), answer=program, fields=fields)
            )
        outputs[branch] = values
    for prior, control, reader in zip(*outputs.values(), strict=True):
        check(
            control["fields"][1:] == prior["fields"][1:] and control["fields"][0] == reader["fields"][0],
            "control head mismatch",
        )
    return outputs


def seal(engine):
    check(not (SEAL.exists() or RECEIPT.exists() or REPORT.exists()), "existing seal")
    _, texts, _ = group_data()
    manifest = metadata(engine)
    outputs = generate(texts)
    check(manifest == metadata(engine), "changed at seal")
    stamp = save_new(SEAL, dict(manifest=manifest, outputs=outputs))
    save_new(RECEIPT, dict(seal=stamp, manifest=stamped(manifest)))
    print("sealed", stamp, flush=True)


def verify(engine):
    manifest = metadata(engine)
    stamp = digest(SEAL)
    frozen = protocol.load(SEAL)
    check(
        protocol.load(RECEIPT) == dict(seal=stamp, manifest=stamped(manifest))
        and manifest == frozen["manifest"],
        "seal drift",
    )
    _, texts, _ = group_data()
    check(frozen["outputs"] == generate(texts), "submission drift")
    return stamp, manifest, frozen["outputs"]


def execute(stamp, labels, texts, outputs, engine, audit):
    bank = vector_bank()
    tests = [bank[f] for f in labels]
    suite = stamped(tests)
    origin = screen(texts)
    keys = list(
        dict.fromkeys(
            (i, o["answer"])
            for branch, rows in outputs.items()
            for i, o in enumerate(rows)
            if branch != "paired" or labels[i][0] == 1
        )
    )
    rows, logs = {}, {}
    for i in range(0, len(keys), protocol.CHUNK):
        jobs = keys[i : i + protocol.CHUNK]
        path = STORE / f"program_shift_batch_{i:03}.json"
        if not audit and not path.exists():
            protocol.judge_chunk(path, stamp, suite, jobs, tests, texts, origin, engine)
        part = protocol.load(path)
        check(part["seal"] == stamp and part["suite"] == suite, "prior run")
        logs[path.name] = digest(path)
        for key, row in zip(jobs, part["rows"], strict=True):
            protocol.validate(row, key, texts, tests, origin)
            rows[key] = row
        print("verified", len(rows), "of", len(keys), flush=True)
    return rows, logs, suite


def summary(labels, outputs, bounds, rows):
    groups = {}
    for name, (start, end) in bounds.items():
        fields = labels[start:end]
        groups[name] = {}
        for branch, values in outputs.items():
            if branch == "paired" and fields[0][0] != 1:
                continue
            verdict = [rows[(i, values[i]["answer"])] for i in range(start, end)]
            solved = [protocol.passing(v) for v in verdict]
            enacted = [tuple(v["fields"]) for v in values[start:end]]
            exact = [x == y for x, y in zip(enacted, fields, strict=True)]
            failures = [
                dict(
                    item=j + 1,
                    prediction=list(p),
                    expected=list(y),
                    status=v["status"],
                    passed=v["passed"],
                )
                for j, (s, p, y, v) in enumerate(zip(solved, enacted, fields, verdict, strict=True))
                if not s
            ]
            groups[name][branch] = dict(
                items=len(fields),
                screened=sum(solved),
                status=dict(Counter(r["status"] for r in verdict)),
                overlap=sum(bool(v["origin"]["overlap"]) for v in verdict),
                matched=sum(v["passed"] for v in verdict),
                cases=sum(v["total"] for v in verdict),
                all_fields=sum(exact),
                correct_fields_but_failed=sum(x and not s for x, s in zip(exact, solved, strict=True)),
                by_axis={
                    a: sum(x[i] == y[i] for x, y in zip(enacted, fields, strict=True))
                    for i, a in enumerate(("graph", *AXES[1:]))
                },
                single_change={
                    ("graph" if a == AXES[0] else a): v
                    for a, v in protocol.paired(fields, solved).items()
                },
                failures=failures,
            )
        print(name, {k: v["screened"] for k, v in groups[name].items()}, flush=True)
    joint = {}
    for branch in ("paired_with_graph", "shift"):

        def fail(group):
            return {x["item"] for x in groups[group][branch]["failures"]}

        count = groups["blind_dag"][branch]["items"]
        a, b = fail("blind_dag"), fail("blind_bounded")
        joint[branch] = dict(
            pairs=count,
            both=count - len(a | b),
            neither=len(a & b),
            dag_only=len(b - a),
            bounded_only=len(a - b),
        )
    return groups, joint


def main(step):
    setup()
    engine = protocol.worker()
    if step in ("all", "seal"):
        seal(engine)
    if step == "seal":
        return
    audit = step == "audit"
    check(audit or not REPORT.exists(), "report exists")
    stamp, info, outputs = verify(engine)
    labels, texts, bounds = group_data()
    rows, logs, suite = execute(stamp, labels, texts, outputs, engine, audit)
    groups, joint = summary(labels, outputs, bounds, rows)
    check(stamp == digest(SEAL) and info == metadata(engine), "drift during execution")
    report = dict(
        scope="Transfer diagnostic, not the independent hard benchmark. The blind graph pair shares each wording. Prior-author and recombined prompts are development material.",
        attempts=1,
        complexity_checked=False,
        manifest=info,
        seal=stamp,
        submissions=stamped(outputs),
        distinct_jobs=len(rows),
        vectors=suite,
        judgments=logs,
        groups=groups,
        blind_pairs=joint,
    )
    if audit:
        check(report == protocol.load(REPORT), "report drift")
    else:
        save_new(REPORT, report)
    print("verified", digest(REPORT), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("seal", "judge", "all", "audit"))
    main(parser.parse_args().step)
