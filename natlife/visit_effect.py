"""Paired intervention effects on answers and first differing token margins.

Only processes verified, sealed outputs. Does not run or select a model.
"""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import asdict
from statistics import median

from .continual import digest
from .joint_scenes import ROOT, canonical, sha, write_once
from .twin_probe import strict
from .visit_eval import score, suite


def group_effect(rows):
    bias = []
    effect = []
    exact = []
    abstain = 0
    for r in rows:
        a, b = r["margin"]
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError("nonfinite margin")
        bias.append(abs((a - b) / 2))
        effect.append((a + b) / 2)
        exact.append(tuple(x == y for x, y in zip(r["written"], r["targets"], strict=True)))
        abstain += int(strict(r["written"][0]) == strict(r["written"][1]) == strict(r["blank"]))
    return dict(
        score=score(rows),
        literal_correct=sum(map(sum, exact)),
        literal_both=sum(map(all, exact)),
        both_equal_blank=abstain,
        median_abs_bias=median(bias),
        median_abs_effect=median(map(abs, effect)),
        median_signed_effect=median(effect),
        effect_exceeds_bias=sum(abs(v) > u for u, v in zip(bias, effect, strict=True)),
        bias_exceeds_effect=sum(u > abs(v) for u, v in zip(bias, effect, strict=True)),
    )


def verified(tag):
    if not tag.isalnum():
        raise ValueError("invalid tag")
    path = ROOT / "adapters" / ("visits_" + tag + ".details.json")
    record = ROOT / "results" / ("visits_" + tag + ".json")
    report = json.loads(record.read_text("utf8"))
    if digest(path) != report["details"]:
        raise ValueError("different raw decode")
    rows = json.loads(path.read_text("utf8"))
    templates = suite(report["seed"], report["cycles"])
    fingerprint = sha(canonical([(s, [asdict(t) for t in p]) for s, p in templates]))
    if fingerprint != report["probes"]:
        raise ValueError("different probes")
    groups = defaultdict(list)
    for r, (style, pair) in zip(rows, templates, strict=True):
        if (
            style != r["style"]
            or any(
                t.question != r["question"]
                or t.category != r["category"]
                or t.answer != r["targets"][i]
                or list(t.events) != r["events"][i]
                for i, t in enumerate(pair)
            )
            or r["blank"] != r["cleared"]
        ):
            raise ValueError("misaligned probe or reset")
        groups[r["style"]].append(r)
        groups[r["category"].split("_")[0]].append(r)
    total = group_effect(rows)
    changed = {k: [v, total["score"][k]] for k, v in report["all"].items() if v != total["score"][k]}
    return dict(
        model=report["model"],
        sha256=report["sha256"],
        probes=fingerprint,
        details=report["details"],
        original=digest(record),
        score_changes=changed,
        all=total,
        groups={k: group_effect(v) for k, v in groups.items()},
        sources={
            k: digest(ROOT / k)
            for k in ("visit_effect.py", "native_probe.py", "visit_eval.py", "twin_probe.py")
        },
        scope="Margins compare first differing target token after a shared prefix, not full decoding. Bias is the absolute common logit preference; effect is half the difference across histories. Exact punctuation and normalized whole-answer scores are separate.",
    )


def main(tag):
    result = verified(tag)
    out = ROOT / "results" / ("visit_effect_" + tag + ".json")
    write_once(out, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print(result["all"], result["score_changes"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    main(**vars(cli.parse_args()))
