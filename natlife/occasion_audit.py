"""Blinded multi-turn language and sparse search audit.

The independent script only provides the observations and questions to
the student. The expected values and references are scored afterwards.
"""

import argparse
import hashlib
import json
import statistics
from collections import Counter
from time import perf_counter

import torch

from .concept_train import ROOT
from .continual import digest
from .neural_dialogue import restore
from .occasion_bank import OccasionBank
from .occasion_model import NAME
from .refocus import NAME as POLICY
from .spoken_probe import signature


def trace(reader, session, turns, mode, threshold):
    results = []
    state = None
    start = perf_counter()
    for i, (day, s) in enumerate(session + turns, 1):
        then = perf_counter()
        state, out = reader.step(state, s, day, i, mode=mode, threshold=threshold)
        det = dict(status="pass", field="", value="", sources=[], visits=[], probes=[], discovered=0)
        if out:
            det.update(vars(out))
        results.append(dict(**det, ms=round((perf_counter() - then) * 1000, 3)))
    return results, perf_counter() - start


def metrics(reader, scenarios, mode, threshold):
    counts = Counter()
    family = {}
    runs = []
    times = []
    for case in scenarios:
        ev = tuple(case["events"])
        qs = tuple(case["questions"])
        assert len(qs) == len(case["expect"])
        results, _ = trace(reader, ev, qs, mode, threshold)
        whole = True
        first = True
        for index, (out, (status, field, val, wanted)) in enumerate(
            zip(results[len(ev) :], case["expect"], strict=True)
        ):
            answered = out["status"] == "answer"
            match = out["status"] == status and out["field"] == field and out["value"] == val
            exact = match and sorted(out["sources"]) == sorted(wanted)
            first = exact if index == 0 else first
            whole &= exact
            counts.update(
                questions=1,
                answers=int(answered),
                answer_requested=int(status == "answer"),
                false_answer=int(answered and not match),
                correct_answer=int(answered and match),
                correct_status=int(match),
                strict=int(exact),
                origin_exact=int(answered and exact),
                needed=len(wanted),
                cited=len(out["sources"]),
                overlap=len(set(wanted) & set(out["sources"])),
                second=int(index > 0),
                second_strict=int(index > 0 and exact),
                after_unclear=int(index > 0 and not first and exact),
                correct_ambiguity=int(match and status == "ambiguous"),
                ambiguity=int(status == "ambiguous"),
                probes=len(out["probes"]),
                visits=sum(out["visits"]),
                found_after_change=int(
                    answered
                    and exact
                    and out["discovered"] > 1
                    and len(set(out["probes"][: out["discovered"]])) > 1
                ),
            )
            times.append(out["ms"])
            family.setdefault(case["family"], Counter()).update(n=1, strict=int(exact))
        counts.update(scenarios=1, all_strict=int(whole))
        runs.append(dict(id=case["id"], whole=whole, results=results))
    counts["mean_ms"] = round(statistics.mean(times), 4)
    counts["p95_ms"] = sorted(times)[int(0.95 * (len(times) - 1))]
    return dict(total=counts, by_family=family, records=runs)


def evaluate(name, seed=924717, threshold=0.65):
    from .occasion_holdout import cases

    torch.set_num_threads(1)
    dst = ROOT / "results" / f"occasions_{name}_{seed}.json"
    if dst.exists():
        raise FileExistsError(dst)
    ck = restore(name)
    seen = set(ck["examples"])
    for f, expected in ck["meta"]["sources"].items():
        if digest(ROOT / f) != expected:
            raise ValueError("changed " + f)
    if hashlib.sha256("".join(sorted(seen)).encode()).hexdigest() != ck["meta"]["ledger"]:
        raise ValueError("ledger mismatch")
    data = tuple(cases(seed))
    net = OccasionBank.load(name)
    used = [s for c in data for _, s in (*c["events"], *c["questions"])]
    info = dict(
        name=name,
        seed=seed,
        threshold=threshold,
        rows=len(used),
        overlap=sum(signature(s) in seen for s in used),
        hash=hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        files={
            f: digest(ROOT / f)
            for f in (
                "occasion_bank.py",
                "occasion_model.py",
                "occasion_habits.py",
                "occasion_walk.py",
                "occasion_aspect.py",
                "adapters/n1_incremental.pt",
                "occasion_holdout.py",
                "occasion_audit.py",
                "refocus.py",
                "adapters/" + name + ".pt",
                "adapters/" + POLICY + "_checked.pt",
                "adapters/" + POLICY + ".pt",
                "adapters/n1_durability.pt",
            )
        },
        scope="Numeric episodic state and a single live utterance, without archived text or external inference. Each independent probe uses the same trained reader. Strict counts status, field, value and support ids. Already-reviewed scenarios remain diagnostic only.",
        runs={},
    )
    for mode in ("single", "fast", "checked", "adaptive", "walk"):
        result = metrics(net, data, mode, threshold)
        print(mode, dict(result["total"]), flush=True)
        info["runs"][mode] = result
    with dst.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--seed", type=int, default=924717)
    parser.add_argument("--threshold", type=float, default=0.65)
    evaluate(**vars(parser.parse_args()))
