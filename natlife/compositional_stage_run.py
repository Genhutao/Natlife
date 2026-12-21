"""Seal one multi-stage submission per task before importing the offline judge."""

import argparse
import json
from collections import Counter

import torch
from torch.nn import functional as F

from . import compositional_junction_run as base
from .compositional_stage_fit import MODEL, STORE, load, predictions
from .concept_train import ROOT
from .construct_flow import read_before_write
from .construct_structure import code_shape
from .continual import digest
from .induction_codec import signature
from .induction_eval import commit, public_statements
from .induction_rank import interface
from .program_provenance import fingerprint

SEAL = STORE / "compositional_junction_mix_seal.json"
DETAIL = STORE / "compositional_junction_mix_verdicts.json"
REPORT = ROOT / "results/compositional_junction_mix.json"
FILES = (
    "compositional_stage_run.py",
    "induction_rank.py",
    "induction_interface.py",
    "construct_flow.py",
    "construct_eval.py",
    "induction_audit.py",
    "induction_evidence.py",
    "induction_eval.py",
    "program_provenance.py",
    "wasm_judge.py",
)


def sources():
    return {p: digest(ROOT / p) for p in FILES}


def options(text, net):
    # Enumerate at most one well-formed proposal per compatible control
    # layout. No test cases or previous responses participate in selection.
    logits = net.logits([text])[0]
    n = len(net.frames)
    for rank, i in enumerate(logits[:n].argsort(descending=True).tolist()):
        form, pattern, axes = net.frames[i]
        chosen = list(pattern)
        certainty = 1e8
        for indices, variants, offset, ids in axes:
            values = logits[offset : offset + len(variants)] + 0.15 * logits[torch.tensor(ids)].mean(-1)
            score, order = values.topk(2)
            certainty = min(certainty, float(score[0] - score[1]))
            for idx, line in zip(indices, variants[int(order[0])], strict=True):
                chosen[idx] = line
        from .compositional_stage_tree import join

        yield join(form, chosen), float(logits[i]), certainty, rank


def admissible(source):
    return bool(source and code_shape(source).valid and not read_before_write(source))


def choose(question, old, accepted, strong, ensemble, roles):
    # Previously calibrated high-confidence routes are retained. Low confidence
    # requires agreement with the separately trained interface predictor.
    if accepted and admissible(accepted):
        return accepted, "junction", 0
    for k in ("alignment", "tree"):
        source, score = strong[k]
        if score >= ensemble["gates"][k] and admissible(source):
            return source, k, 0
    distribution, attributes = roles
    count = int(distribution.argmax()) + 1
    candidates = []
    if old[1] and admissible(old[0]):
        candidates.append((old[0], "duplex", 0, 0.10))
    if strong["alignment"][0] and admissible(strong["alignment"][0]):
        candidates.append((strong["alignment"][0], "low_alignment", 0, strong["alignment"][1]))
    found = 0
    for source, prob, gap, rank in options(question, ensemble["tree"]):
        if signature(source)[0] == count and admissible(source):
            candidates.append((source, "interface_layout", rank, prob + gap / 2))
            found += 1
            if found == 5:
                break
    if not candidates:
        return old[0], "unfiltered", None

    def preference(entry):
        argc, mask = signature(entry[0])
        truth = torch.tensor(mask, dtype=torch.float32)
        role = F.binary_cross_entropy_with_logits(attributes, truth)
        # Arity and usage provide independent evidence; no labels are available
        # on this side of the sealed file.
        return float(distribution.log_softmax(-1)[argc - 1]) + entry[3] - float(role)

    chosen = max(candidates, key=preference)
    return chosen[:3]


@torch.inference_mode()
def seal():
    from .construct_decode import load_construct

    if SEAL.exists():
        raise FileExistsError("existing immutable submission")
    net, info = load()
    saved, _ = base.read()
    writer, settings = load_construct()
    pointer, meta = interface(info)
    frozen = dict(
        source=sources(),
        baseline=digest(base.MODEL),
        duplex=settings["parent"],
        train=info["training"],
        stages=digest(MODEL),
        pointer=meta["sha256"],
        pair_seed=4312,
        challenge_seed=1729,
        submissions=[],
    )
    questions = public_statements()
    for i in range(0, len(questions), 4):
        batch = questions[i : i + 4]
        proposals = predictions(net, batch)
        counts, roles, _ = pointer.infer(batch)
        for j, (q, old, (flow, _)) in enumerate(
            zip(batch, writer.duplex.generate(batch), saved.generate(batch), strict=True)
        ):
            candidate, rule, rank = choose(
                q, old, flow, {k: v[j] for k, v in proposals.items()}, net, (counts[j], roles[j])
            )
            frozen["submissions"].append(
                dict(
                    question_sha256=fingerprint(q),
                    answer=candidate,
                    eos=bool(old[1]) if rule == "unfiltered" else True,
                    diag=dict(chosen=rule, rank=rank),
                )
            )
        print("sealed candidates", i + len(batch), flush=True)
    if sources() != frozen["source"] or digest(MODEL) != frozen["stages"]:
        raise RuntimeError("model or code changed")
    print("seal", commit(SEAL, frozen), flush=True)


def judge(audit=False):
    from .construct_eval import clean
    from .construct_eval import judge as offline
    from .induction_audit import family, require
    from .induction_eval import cases, compare
    from .induction_train import corpus
    from .program_provenance import Provenance, known

    if not audit and (DETAIL.exists() or REPORT.exists()):
        raise FileExistsError("use audit to recheck frozen results")
    record = json.loads(SEAL.read_text(encoding="utf8"))
    stamp = digest(SEAL)
    _, info = load()
    _, meta = interface(info)
    base.read()
    require(record["source"] == sources() and record["stages"] == digest(MODEL), "experiment changed")
    require(
        record["baseline"] == digest(base.MODEL) and record["pointer"] == meta["sha256"], "model changed"
    )
    require(record["duplex"] == digest(STORE / "n1_duplex.pt"), "duplex changed")
    train, test = corpus()
    require(
        record["train"] == base.stamp(train) == info["training"], "historical demonstrations changed"
    )
    require((record["pair_seed"], record["challenge_seed"]) == (4312, 1729), "different test seeds")
    training = {p.source for p in train + test}
    families = {family(s) for s in training}
    require(None not in families, "unparseable historical code")
    suite = cases(training)
    origin = Provenance(known("n1_duplex"))
    if audit:
        detail = json.loads(DETAIL.read_text(encoding="utf8"))
    else:
        detail = {}
        offline(record["submissions"], detail, suite, stamp)
        commit(DETAIL, detail)
    require(
        detail["source"] == stamp
        and detail["attempts"] == 1
        and detail["pyodide"] == "0.27.7"
        and not detail["complexity_checked"],
        "judge mismatch",
    )
    rows = detail["cases"]
    for entry, output, (question, prompt, tests, metadata) in zip(
        record["submissions"], rows, suite, strict=True
    ):
        require(entry["question_sha256"] == fingerprint(prompt), "prompt changed")
        require(all(output[k] == v for k, v in {**entry, **metadata}.items()), "changed submission")
        require(
            output["total"] == len(tests) and output["static"] == clean(output["answer"]),
            "test mismatch",
        )
        require(
            origin.check(question, prompt, output["answer"]) == output["origin"], "provenance mismatch"
        )
    previous = json.loads(base.DETAIL.read_text(encoding="utf8"))["junction"]["cases"]
    history = json.loads(base.SUMMARY.read_text(encoding="utf8"))
    require(
        history["evidence"] == digest(base.DETAIL) and history["seal"] == digest(base.SEAL),
        "baseline changed",
    )
    report = dict(
        protocol="One complete submission per exercise. Historical single-interface comparison. No pooling, no complexity guarantee.",
        judge=detail["pyodide"],
        attempts=1,
        complexity_checked=False,
        files=sources(),
        seal=stamp,
        detail=digest(DETAIL),
        baseline=digest(base.SUMMARY),
        checkpoint=digest(MODEL),
        groups={},
    )
    for name, part, old in (
        ("challenge", rows[:20], previous[:20]),
        ("pairs", rows[20:], previous[20:]),
    ):
        summary = base.aggregate(part, families)
        summary["change"] = compare(old, part)
        summary["static"] = sum(r["static"] for r in part)
        summary["independent_by_branch"] = Counter(
            r["diag"]["chosen"]
            for r in part
            if r["status"] == "small_cases_passed" and not r["origin"]["overlap"]
        )
        print(name, summary, flush=True)
        report["groups"][name] = summary
    require(stamp == digest(SEAL), "prediction changed during judge")
    if audit:
        require(report == json.loads(REPORT.read_text(encoding="utf8")), "report drift")
    else:
        commit(REPORT, report)
    print("verified", digest(REPORT), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["seal", "judge", "audit", "all"], default="all")
    step = p.parse_args().step
    if step in ("seal", "all"):
        seal()
    if step in ("judge", "all", "audit"):
        judge(step == "audit")
