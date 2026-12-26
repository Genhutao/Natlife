"""Evaluate checkpoints on identical, append-only development cohorts.

Verify the frozen parent history including the actual development records, not
just the names of the archives. The latest cohort can be evaluated before it
is used for training. No training answers or raw transcripts leave local storage.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from random import Random
from statistics import fmean
from time import monotonic

import torch

from .breadth_eval import (
    ROOT,
    STORE,
    AdharaClient,
    canonical,
    development,
    digest,
    fold_for_inference,
    fork_row,
    fork_stats,
    language_row,
    language_stats,
    sha,
    write_once,
)
from .fork_archive import load
from .wave_archive import history


def cohorts(rows, parents):
    allrows = {r["uid"]: r for r in rows}
    if len(allrows) != len(rows):
        raise ValueError("duplicate item")
    earlier = {r["uid"]: r for r in parents if r["part"] == "dev"}
    for uid, old in earlier.items():
        if allrows.get(uid) != old:
            raise ValueError("missing or altered earlier dev row")
    for old in parents:
        if old["uid"] in allrows and allrows[old["uid"]] != old:
            raise ValueError("role drift")
    return {
        uid: "prior" if uid in earlier else "new" for uid, r in allrows.items() if r["part"] == "dev"
    }


def validate_wave(tag, trained):
    if not tag.isalnum():
        raise ValueError("bad id")
    rows, meta = load(tag)
    parents = meta["parents"]
    if tag in parents or not parents:
        raise ValueError("bad lineage")
    old, observed = history(list(parents))
    if observed != parents:
        raise ValueError("parent drift")
    choices = {tag: meta["sha256"], **parents}
    if choices.get(trained["archive"]) != trained["sha256"]:
        raise ValueError("unknown training archive")
    groups = cohorts(rows, old)
    language, forks = development(rows, meta)
    counts = Counter(groups[r["uid"]] for r in language)
    if not counts["prior"] or counts["new"] != meta["new"]["folds"]["dev"]["groups"]:
        raise ValueError("missing cohort")
    return meta, language, forks, groups


def names(tag):
    if not tag.isalnum():
        raise ValueError("bad tag")
    return ROOT / "results" / ("wave_eval_" + tag + ".json"), STORE / (
        "wave_eval_" + tag + ".details.json"
    )


def materials():
    return {
        s: digest(ROOT / s)
        for s in (
            "wave_eval.py",
            "breadth_eval.py",
            "fork_archive.py",
            "wave_archive.py",
            "joint_scenes.py",
            "scene_batch.py",
            "distill.py",
            "adhara_lora.py",
        )
    }


@torch.inference_mode()
def run(name, tag, archive, threads=3):
    result, local = names(tag)
    if not name.isalnum() or threads < 1:
        raise ValueError("bad model")
    if result.exists() or local.exists():
        raise FileExistsError(tag)
    path = STORE / (name + ".pt")
    train = json.loads((ROOT / "results" / ("train_" + name + ".json")).read_text("utf8"))
    if digest(path) != train["sha256"]:
        raise ValueError("checkpoint changed")
    meta, language, forks, groups = validate_wave(archive, train["curriculum"])
    sources = materials()
    fw = AdharaClient(lora_path=str(path), threads=threads).fw
    if fw.digest_before != train["base"] or fold_for_inference(fw.model) != train["modules"]:
        raise ValueError("base or module count changed")
    fw.model.eval()
    start = monotonic()
    before = fw.state_digest()
    raw = {"forks": [fork_row(fw, r) for r in forks], "language": []}
    print(name, "pairs", len(forks), flush=True)
    for i, r in enumerate(language, 1):
        row = language_row(fw, r)
        row["cohort"] = groups[r["uid"]]
        raw["language"].append(row)
        if not i % 50:
            print(i, len(language), round(monotonic() - start), flush=True)
    if fw.state_digest() != before or digest(path) != train["sha256"] or sources != materials():
        raise ValueError("evaluation changed")
    summary = {
        k: language_stats([r for r in raw["language"] if k == "all" or r["cohort"] == k])
        for k in ("all", "prior", "new")
    }
    write_once(local, canonical(raw).encode())
    report = dict(
        model=name,
        sha256=train["sha256"],
        training=train["curriculum"]["archive"],
        base=train["base"],
        folded=before,
        archive=archive,
        archive_sha256=meta["sha256"],
        development=sha(canonical([r["uid"] for r in language + forks])),
        tokenizer=digest(fw.soul_dir / "tokenizer.json"),
        sources=sources,
        threads=threads,
        torch=str(torch.__version__),
        groups=summary,
        forks=fork_stats(raw["forks"]),
        details=digest(local),
        elapsed=round(monotonic() - start, 2),
        scope="Held-out teacher-forced NLL with EOS. Prior development cohorts retain their records. New means absent from earlier development cohorts. Semantic overlap remains possible. No free-running ability inferred.",
    )
    write_once(result, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print("complete", name, summary["new"]["all"], flush=True)


def paired(a, b, *, seed=33429, repeats=2000):
    if not a or len(a) != len(b):
        raise ValueError("unpaired scores")

    def value(r):
        return fmean(v / n for v, n in zip(r["nll"], r["lengths"], strict=True))

    delta = []
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in ("uid", "cohort", "family", "positions", "lengths")):
            raise ValueError("misaligned targets")
        delta.append(value(y) - value(x))
    rng = Random(seed)
    n = len(delta)
    boots = sorted(fmean(rng.choices(delta, k=n)) for _ in range(repeats))
    return dict(
        n=n,
        mean=fmean(delta),
        improved=sum(v < 0 for v in delta),
        worse=sum(v > 0 for v in delta),
        lower=boots[int(0.025 * repeats)],
        upper=boots[int(0.975 * repeats) - 1],
        seed=seed,
        resamples=repeats,
    )


def compare(tags):
    if len(tags) != 2 or tags[0] == tags[1]:
        raise ValueError("two different tags")
    reports = []
    rows = []
    for tag in tags:
        path, local = names(tag)
        meta = json.loads(path.read_text("utf8"))
        if meta["details"] != digest(local) or meta["sources"] != materials():
            raise ValueError("artifact changed")
        reports.append(meta)
        rows.append(json.loads(local.read_text("utf8"))["language"])
    a, b = reports
    if any(a[k] != b[k] for k in ("development", "base", "tokenizer", "archive_sha256", "sources")):
        raise ValueError("comparison changed")
    out = {
        k: paired(*[[x for x in r if k == "all" or x["cohort"] == k] for r in rows])
        for k in ("all", "prior", "new")
    }
    result = dict(
        reports={tag: digest(names(tag)[0]) for tag in tags},
        difference=out,
        scope="Second minus first, each dialogue contributes the mean of its per-answer token NLLs. Negative favors second. Percentile bootstrap by dialogue, not a test of semantic equivalence.",
    )
    write_once(
        ROOT / "results" / ("wave_delta_" + "_".join(tags) + ".json"),
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
    )
    print(out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    modes = cli.add_subparsers(dest="mode", required=True)
    score = modes.add_parser("score")
    for key in ("tag", "archive", "name"):
        score.add_argument("--" + key, required=True)
    score.add_argument("--threads", type=int, default=3)
    modes.add_parser("compare").add_argument("tags", nargs=2)
    args = vars(cli.parse_args())
    (run if args.pop("mode") == "score" else compare)(**args)
