"""Train on historical code only, freeze two branches and audit both in the offline judge.

Generated programs and per-item judgements stay in the ignored adapters directory.
The tracked report contains only manifests and aggregate counts.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict

import torch

from .compositional_junction import Slots, edges, fit, induce, threshold
from .concept_train import ROOT
from .continual import digest
from .induction_eval import commit, public_statements
from .induction_train import corpus
from .program_provenance import fingerprint, structural

STORE = ROOT / "adapters"
MODEL = STORE / "compositional_junction.pt"
SEAL = STORE / "compositional_junction_sealed.json"
DETAIL = STORE / "compositional_junction_verdicts.json"
SUMMARY = ROOT / "results/compositional_junction.json"
FILES = (
    "compositional_junction.py",
    "compositional_junction_run.py",
    "construct_projection.py",
    "construct_decode.py",
    "construct_structure.py",
    "construct_eval.py",
    "induction_train.py",
    "induction_eval.py",
    "induction_codec.py",
    "program_provenance.py",
    "wasm_judge.py",
)
ARMS = ("duplex", "junction")


def manifest():
    return {f: digest(ROOT / f) for f in FILES}


def stamp(part):
    return fingerprint(json.dumps([(p.source, p.statements) for p in part], ensure_ascii=False))


def calibrate(net, rows):
    samples = [(q, set(edges(row.source))) for row in rows for q in row.statements]
    values = []
    for (_, options), (answer, margin) in zip(samples, net.read([q for q, _ in samples]), strict=True):
        domain = any(o.emit in net.producers and o.accept in net.consumers for o in options)
        values.append((margin, domain, answer in options))
    net.gate = threshold(values)
    return dict(
        prompts=len(samples),
        reachable=sum(ok for _, ok, _ in values),
        joint=sum(y for _, _, y in values),
        accepted=sum(m >= net.gate for m, _, _ in values),
        accepted_correct=sum(m >= net.gate and y for m, _, y in values),
        false_accepts=sum(m >= net.gate and not ok for m, ok, _ in values),
        gate=net.gate,
    )


def train():
    train, held = corpus()
    if {row.label for row in train} & {row.label for row in held}:
        raise ValueError("validation overlaps")
    graph = induce({p.source: tuple(edges(p.source)) for p in train})
    if not graph or any(structural(src) != structural(e.materialize()) for src, e in graph.items()):
        raise ValueError("data flow cuts do not round trip")
    data = [(q, graph[p.source]) for p in train if p.source in graph for q in p.statements]
    net = fit(data)
    metrics = calibrate(net, held)
    info = dict(
        training=stamp(train),
        calibration=stamp(held),
        programs=len(train),
        calibration_programs=len(held),
        support=3,
        paired=len(graph),
        texts=len(data),
        producers=len(net.producers),
        consumers=len(net.consumers),
        coefficients=net.weights.numel(),
        diagnostic=metrics,
        files=manifest(),
    )
    temp = MODEL.with_suffix(".pending")
    torch.save(dict(net=asdict(net), info=info), temp)
    temp.replace(MODEL)
    print("trained", len(data), metrics, "checkpoint", digest(MODEL), flush=True)


def read():
    saved = torch.load(MODEL, weights_only=True, map_location="cpu")
    if saved["info"]["files"] != manifest():
        raise ValueError("source changed")
    return Slots(**saved["net"]), saved["info"]


@torch.inference_mode()
def seal():
    from .construct_decode import load_construct

    net, meta = read()
    base, base_info = load_construct()
    frozen = dict(
        model=digest(MODEL),
        duplex=base_info["parent"],
        info=meta,
        pair_seed=4312,
        challenge_seed=1729,
        submissions={a: [] for a in ARMS},
    )
    texts = public_statements()
    for i in range(0, len(texts), 4):
        batch = texts[i : i + 4]
        generated = base.duplex.generate(batch)
        for q, (original, eos), (candidate, margin) in zip(
            batch, generated, net.generate(batch), strict=True
        ):
            for name in ARMS:
                use = name == "junction" and bool(candidate)
                frozen["submissions"][name].append(
                    dict(
                        question_sha256=fingerprint(q),
                        answer=candidate if use else original,
                        eos=True if use else bool(eos),
                        diag=dict(chosen="junction" if use else "duplex", margin=margin),
                    )
                )
        print("generated", i + len(batch), flush=True)
    if meta["files"] != manifest() or frozen["model"] != digest(MODEL):
        raise ValueError("changed during inference")
    print("sealed", commit(SEAL, frozen), flush=True)


def aggregate(rows, parents):
    from .induction_audit import family
    from .induction_evidence import facts

    n = len(rows)
    result = facts(rows, n, {20: 1373, 48: 576}[n])
    result["branches"] = Counter(r["diag"]["chosen"] for r in rows)
    result["question_overlap"] = sum(r["origin"]["same_question"] for r in rows)
    result["independent_new_shape"] = sum(
        r["status"] == "small_cases_passed"
        and not r["origin"]["overlap"]
        and family(r["answer"]) not in parents
        for r in rows
    )
    return result


def judge(recheck=False):
    from .construct_eval import judge as offline
    from .induction_audit import family, require
    from .induction_eval import cases, compare
    from .program_provenance import Provenance, known

    seal_digest = digest(SEAL)
    record = json.loads(SEAL.read_text(encoding="utf8"))
    _, info = read()
    train_part, valid_part = corpus()
    require(record["info"] == info and record["model"] == digest(MODEL), "checkpoint differs")
    require(record["duplex"] == digest(STORE / "n1_duplex.pt"), "duplex changed")
    require(
        info["training"] == stamp(train_part) and info["calibration"] == stamp(valid_part),
        "changed demonstrations",
    )
    sources = {row.source for row in train_part + valid_part}
    controls = {family(s) for s in sources}
    require(None not in controls, "unknown control")
    suite = cases(sources)
    unique = Provenance(known("n1_duplex"))
    frozen = record["submissions"]
    require(
        set(frozen) == set(ARMS) and (record["pair_seed"], record["challenge_seed"]) == (4312, 1729),
        "metadata mismatch",
    )
    for items in frozen.values():
        require(
            [r["question_sha256"] for r in items] == [fingerprint(q[1]) for q in suite], "prompts differ"
        )
    if recheck:
        detail = json.loads(DETAIL.read_text(encoding="utf8"))
    else:
        detail = {}
    report = dict(
        protocol="One sealed submission per task and branch. The two fixed suites are development regressions. No pooling or asymptotic claim.",
        checkpoint=record["model"],
        baseline=record["duplex"],
        seal=seal_digest,
        trained=info,
        branches={},
        judge="Pyodide 0.27.7",
        attempts=1,
        complexity_checked=False,
    )
    for branch in ARMS:
        if not recheck:
            detail[branch] = {}
            offline(frozen[branch], detail[branch], suite, seal_digest)
            commit(DETAIL, detail)
        data = detail[branch]
        require(
            data["source"] == seal_digest
            and data["attempts"] == 1
            and data["pyodide"] == "0.27.7"
            and not data["complexity_checked"],
            "judge changed",
        )
        rows = data["cases"]
        for output, entry, (question, prompt, tests, meta) in zip(
            rows, frozen[branch], suite, strict=True
        ):
            require(all(output[k] == v for k, v in {**entry, **meta}.items()), "prediction changed")
            require(
                len(tests) == output["total"]
                and unique.check(question, prompt, entry["answer"]) == output["origin"],
                "provenance mismatch",
            )
        report["branches"][branch] = dict(
            challenge=aggregate(rows[:20], controls), pairs=aggregate(rows[20:], controls)
        )
        print(branch, report["branches"][branch], flush=True)
        require(seal_digest == digest(SEAL), "seal changed")
    a, b = [detail[name]["cases"] for name in ARMS]
    report["change"] = dict(challenge=compare(a[:20], b[:20]), pairs=compare(a[20:], b[20:]))
    report["evidence"] = digest(DETAIL)
    if recheck:
        require(report == json.loads(SUMMARY.read_text(encoding="utf8")), "report changed")
    else:
        commit(SUMMARY, report)
    print("verified", digest(SUMMARY), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["train", "seal", "judge", "audit", "all"], default="all")
    args = parser.parse_args()
    if args.step in ("train", "all"):
        train()
    if args.step in ("seal", "all"):
        seal()
    if args.step in ("judge", "all", "audit"):
        judge(args.step == "audit")
