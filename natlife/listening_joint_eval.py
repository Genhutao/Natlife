"""Check held-out narrative grounding and separately score turn-taking cues.

All sentences training an encoder head are replayed for overlap checks.
Paired success requires both changed outcomes and the correct event pointers.
These are component measurements. Test the deployed dispatch in a browser too.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_course import norm, read_pairs, split
from .listening_eval import audit, cases, natural, score
from .listening_fit import NAME
from .listening_joint import LABELS, load
from .listening_joint_fit import PARENT, archive, stream, update
from .quantity_net import code


def cohort_args(dataset):
    return tuple(dataset[k] for k in ("start", "stop", "seed", "through"))


def verify(tag, probe):
    log = ROOT / "results" / ("train_" + NAME + tag + ".json")
    info = json.loads(log.read_text("utf8"))
    if info["parent"] != PARENT or info["tag"] != tag or info["checkpoint"] != NAME + tag + ".pt":
        raise ValueError("unrecognized fit")
    if info["sha256"] != digest(ROOT / "adapters" / info["checkpoint"]) or any(
        digest(ROOT / p) != s for p, s in info["sources"].items()
    ):
        raise ValueError("model or materials have changed")
    rows, reserved, spec = archive(*cohort_args(info["teacher"]))
    if spec != info["teacher"]:
        raise ValueError("changed teacher snapshot")
    protected = {
        norm(t)
        for i, row in read_pairs(*cohort_args(spec))
        if split(i, spec["seed"]) <= 1
        for t in row[:6]
    }
    parent = audit(PARENT[len(NAME) :], probe | protected)
    if parent["sha256"] != info["parent_sha256"]:
        raise ValueError("model lineage drift")
    h = sha256()
    training = set()
    blocks = stream(info["seed"], info["width"], rows, reserved)
    for _ in range(info["steps"]):
        block = next(blocks)
        update(h, block)
        training.update(norm(ex.text) for ex, _ in block)
    if h.hexdigest() != info["row_sha256"] or reserved & training:
        raise ValueError("row digest drift or holdout exposure")
    return dict(
        sha256=info["sha256"],
        history=h.hexdigest(),
        teacher=spec,
        probe_size=len(probe),
        probe_matches=len(probe & training),
        protected_size=len(protected),
        protected_matches=len(protected & training),
        parent=parent,
    )


@torch.inference_mode()
def timing(model, cohort, partition):
    samples = []
    for i, row in read_pairs(*cohort_args(cohort)):
        if split(i, cohort["seed"]) != partition:
            continue
        h, c, e, a, b, q = row[:6]
        samples.extend([(h, "hold"), (q, "release")] + [(t, "ordinary") for t in (c, e, a, b)])
    by_label = {}
    confidence = {}
    for start in range(0, len(samples), 48):
        batch = samples[start : start + 48]
        _, _, scores = model.reader.joint(*code([s for s, k in batch]))
        probs, index = scores.softmax(1).max(1)
        for (_, k), v, p in zip(batch, index, probs, strict=True):
            actual = LABELS[int(v)]
            by_label.setdefault(k, Counter())[actual] += 1
            confidence.setdefault(k, Counter())[actual if float(p) >= 0.92 else "abstain"] += 1
    return dict(raw=by_label, advice=confidence)


def run(tag, output, sealed=False):
    if not tag.isalnum() or not output.isalnum():
        raise ValueError("bad name")
    torch.set_num_threads(1)
    probe = set()
    model = load(NAME + tag)
    result = score(model, list(cases()), probe)
    report = verify(tag, probe)
    cohort = report["teacher"]
    result.update(
        check=report,
        model=tag,
        evaluators={k: digest(ROOT / k) for k in ("listening_joint_eval.py", "listening_eval.py")},
        scope="Semantic outcomes, request type, source, and separate timing suggestions. Neither a full session nor a score of free-form empathy. Same-provider synthetic review. Parent overlap is computed on the union of regression and held-out surfaces.",
    )
    for k in [1, 0] if sealed else [1]:
        name = "test" if k == 0 else "dev"
        result["natural_" + name] = natural(model, cohort, k)
        result["turn_" + name] = timing(model, cohort, k)
        print(name, result["natural_" + name], result["turn_" + name], flush=True)
    print(
        "regression",
        {k: (v["passed"], v["total"], v["both"]) for k, v in result["groups"].items()},
        flush=True,
    )
    print(
        "overlap",
        report["probe_matches"],
        report["parent"]["overlap"],
        report["protected_matches"],
        flush=True,
    )
    with (ROOT / "results" / ("listening_joint_" + output + ".json")).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("output")
    p.add_argument("--sealed", action="store_true")
    run(**vars(p.parse_args()))
