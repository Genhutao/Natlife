"""Fit two models, freeze both before tests, then judge and audit all submissions."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from random import Random

import torch

from . import compositional_stage_course as course
from .compositional_trajectory import Trajectory, train
from .compositional_trajectory_verify import ROOT, verified
from .continual import digest
from .induction_eval import commit, public_statements
from .program_provenance import Provenance, fingerprint, known

STORE = ROOT / "adapters"
MODEL = STORE / "compositional_trajectory.pt"
SEAL = STORE / "compositional_trajectory_sealed.json"
DETAIL = STORE / "compositional_trajectory_details.json"
SUMMARY = ROOT / "results/compositional_trajectory.json"
ARMS = ("historical", "expanded")
SEEDS = {"challenge": 1729, "course": 8837, "wording": 941}
FILES = (
    "compositional_trajectory.py",
    "compositional_trajectory_run.py",
    "compositional_trajectory_verify.py",
    "compositional_stage_course.py",
    "induction_eval.py",
    "induction_codec.py",
    "induction_sections.py",
    "induction_audit.py",
    "induction_evidence.py",
    "construct_projection.py",
    "construct_structure.py",
    "construct_eval.py",
    "program_provenance.py",
    "wasm_judge.py",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def manifests(rows):
    return dict(
        files={p: digest(ROOT / p) for p in FILES},
        historical=fingerprint(json.dumps(rows, ensure_ascii=False)),
        teaching=verified(),
        seeds=SEEDS,
    )


def questions():
    rng = Random(SEEDS["wording"])
    tests = [rng.choice(course.statements(t)) for t in course.split(True)]
    check(len(tests) == 96 and len(set(tests)) == 96, "held combinations changed")
    return public_statements()[:20] + tests


def fit():
    rows = list(known("n1_duplex"))
    info = manifests(rows)
    models = {}
    for arm in ARMS:
        stream = rows if arm == "historical" else rows + list(course.training())
        net, info[arm + "_model"] = train(stream)
        models[arm] = asdict(net)
        print(arm, info[arm + "_model"], flush=True)
    save = MODEL.with_suffix(".pending")
    torch.save(dict(nets=models, info=info), save)
    save.replace(MODEL)


@torch.inference_mode()
def seal():
    stamp = digest(MODEL)
    checkpoint = torch.load(MODEL, weights_only=True, map_location="cpu")
    common = manifests(list(known("n1_duplex")))
    info = checkpoint["info"]
    check(all(info[k] == v for k, v in common.items()), "checkpoint manifest changed")
    texts = questions()
    data = dict(info=info, checkpoint=stamp, predictions={})
    for arm in ARMS:
        model = Trajectory(**checkpoint["nets"][arm])
        predictions = []
        for q, (answer, graph) in zip(texts, model.generate(texts), strict=True):
            predictions.append(
                dict(question_sha256=fingerprint(q), answer=answer, diag=dict(graph=graph))
            )
        data["predictions"][arm] = predictions
        print("generated", arm, len(predictions), flush=True)
    check(stamp == digest(MODEL), "checkpoint changed")
    print("sealed", commit(SEAL, data), flush=True)


def suite(sources):
    # No held reference vectors are requested before this point.
    from .induction_eval import cases

    items = cases(sources)[:20]
    for i, (question, spec) in enumerate(zip(questions()[20:], course.split(True), strict=True)):
        vectors = course.examples(spec, seed=SEEDS["course"])
        items.append((question, question, vectors, dict(group="course", index=i)))
    return items


def summary(rows, n, samples, controls):
    from .induction_audit import family
    from .induction_evidence import facts

    stats = facts(rows, n, samples)
    stats.update(
        question_overlap=sum(r["origin"]["same_question"] for r in rows),
        independent_new_shape=sum(
            r["status"] == "small_cases_passed"
            and not r["origin"]["overlap"]
            and family(r["answer"]) not in controls
            for r in rows
        ),
        active_graphs=len(Counter(r["diag"]["graph"] for r in rows)),
    )
    return stats


def judge(audit=False):
    from .construct_eval import judge as offline
    from .induction_audit import family

    stamp = digest(SEAL)
    data = json.loads(SEAL.read_text(encoding="utf8"))
    old = list(known("n1_duplex"))
    common = manifests(old)
    checkpoint = torch.load(MODEL, weights_only=True, map_location="cpu")
    check(data["checkpoint"] == digest(MODEL) and data["info"] == checkpoint["info"], "wrong model")
    check(all(data["info"][k] == v for k, v in common.items()), "wrong training stream")
    check(set(data["predictions"]) == set(ARMS), "wrong arms")
    table = old + list(course.training())
    sources = {s for _, s, _ in table}
    unique = Provenance(table)
    controls = {family(s) for s in sources}
    check(None not in controls, "control extraction failure")
    for branch in data["predictions"].values():
        check(
            [o["question_sha256"] for o in branch] == list(map(fingerprint, questions())), "prompt drift"
        )
    entries = suite(sources)
    detail = json.loads(DETAIL.read_text(encoding="utf8")) if audit or DETAIL.exists() else {}
    report = dict(
        protocol="One frozen submission per task and model. Offline test cases only. No pooling.",
        explicitly_screened="Union of historical training and additional demonstrations for both arms.",
        seal=stamp,
        checkpoint=data["checkpoint"],
        training=data["info"],
        pyodide="0.27.7",
        attempts=1,
        complexity_checked=False,
        arms={},
    )
    for arm in reversed(ARMS):
        report["arms"][arm] = {}
        for name, lo, hi, n, samples in [("challenge", 0, 20, 20, 1373), ("course", 20, 116, 96, 2304)]:
            tag = f"{arm}_{name}"
            outputs = data["predictions"][arm][lo:hi]
            problems = entries[lo:hi]
            if not audit and (tag not in detail or detail[tag]["source"] != stamp):
                detail[tag] = {}
                offline(outputs, detail[tag], problems, stamp)
                for row, (q, prompt, _, _) in zip(detail[tag]["cases"], problems, strict=True):
                    row["origin"] = unique.check(q, prompt, row["answer"])
                # Remove stale metrics computed against historical controls only.
                detail[tag].pop("summary")
                detail[tag].update(training_statements=unique.count, training_programs=len(unique.exact))
                commit(DETAIL, detail)
            run = detail[tag]
            check(
                run["source"] == stamp
                and run["attempts"] == 1
                and run["pyodide"] == "0.27.7"
                and not run["complexity_checked"],
                "judge metadata changed",
            )
            for result, submission, (q, prompt, tests, meta) in zip(
                run["cases"], outputs, problems, strict=True
            ):
                check(
                    all(result[k] == v for k, v in {**submission, **meta}.items()),
                    "sealed answer changed",
                )
                check(
                    result["total"] == len(tests)
                    and unique.check(q, prompt, result["answer"]) == result["origin"],
                    "wrong provenance",
                )
            scores = summary(run["cases"], n, samples, controls)
            check(stamp == digest(SEAL) and data["checkpoint"] == digest(MODEL), "seal changed")
            report["arms"][arm][name] = scores
            print(tag, scores, flush=True)
    print("summary", commit(SUMMARY, report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["all", "fit", "seal", "judge", "audit"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.step in ("all", "fit"):
        fit()
    if args.step in ("all", "seal"):
        seal()
    if args.step in ("all", "judge", "audit"):
        judge(audit=args.step == "audit")


if __name__ == "__main__":
    main()
