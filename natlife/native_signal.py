"""Causal replay of the actual Adhara temporary weights after repeated experiences.

The ordinary decode sees only one question and one arm's W1,W2. A second
measurement uses a shared response prefix, never the first distinguishing
token. Interventions replace subsets with the *other arm* for diagnosis only.
No gain or layer selection for generation is fitted on these evaluations.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from statistics import median
from time import monotonic

import torch

from .batch_decode import client_for
from .continual import digest
from .joint_fit import STORE
from .joint_scenes import ROOT, canonical, write_once
from .native_probe import decode
from .native_train import encode, first
from .twin_probe import strict
from .visit_eval import suite


def banks(model):
    return tuple(
        module for module in model.modules() if hasattr(module, "live_W1") and hasattr(module, "live_W2")
    )


def capture(modules):
    return tuple((m.live_W1.clone(), m.live_W2.clone()) for m in modules)


def restore(modules, snapshot):
    for m, (u, v) in zip(modules, snapshot, strict=True):
        if m.live_W1.shape != u.shape or m.live_W2.shape != v.shape:
            raise ValueError("incompatible bank")
        m.live_W1.copy_(u)
        m.live_W2.copy_(v)


def blend(a, b, indices):
    # Select complete banks. No mixing raw tokens or momentum.
    return tuple(y if i in indices else x for i, (x, y) in enumerate(zip(a, b, strict=True)))


def gap(a, b):
    return [
        math.hypot(float((x - u).norm()), float((y - v).norm()))
        for (x, y), (u, v) in zip(a, b, strict=True)
    ]


def energy(xs):
    return math.sqrt(math.fsum(v * v for v in xs))


def slices(n):
    if n < 3:
        raise ValueError("need at least three memory banks")
    return {
        name: tuple(range(n * j // 3, n * (j + 1) // 3))
        for j, name in enumerate(("early", "middle", "late"))
    }


def first_margin(model, ids, left, right):
    # A forward hook reduces LM projection work without altering any hidden states.
    h = model.lm_head.register_forward_pre_hook(lambda _, xs: (xs[0][:, -1:, :],))
    try:
        logits = model(ids, use_live_memory=True)["logits"][0, -1]
    finally:
        h.remove()
    margin = float(logits[left] - logits[right])
    if not math.isfinite(margin):
        raise ValueError("nonfinite logit gap")
    return margin


@torch.inference_mode()
def experiment(fw, twins, sealed):
    model = fw.model
    mem = banks(model)
    if not mem:
        raise ValueError("no native live weights")
    data = [encode(fw.tokenizer, t) for t in twins]
    query = data[0][1]
    a, b = [r[2] for r in data]
    diff = first(a, b)
    if query != data[1][1] or a[:diff] != b[:diff] or data[0][0][-1] != data[1][0][-1]:
        raise ValueError("invalid counterfactual")
    ids = torch.tensor([query + a[:diff]])
    changed = [i for i, (u, v) in enumerate(zip(data[0][0], data[1][0], strict=True)) if u != v]
    if not changed or changed[-1] >= len(data[0][0]) - 1:
        raise ValueError("expected common suffix")
    model.sync_live_memory_from_init()
    baseline = capture(mem)
    blank = first_margin(model, ids, a[diff], b[diff])
    left = []
    distance = []
    trajectory = []
    ends = []
    for j, (events, _, _) in enumerate(data):
        model.sync_live_memory_from_init()
        margins = []
        for i, event in enumerate(events):
            model.memorize_online(event, steps=3, allow_grow=False)
            current = capture(mem)
            if j == 0:
                left.append(current)
            else:
                distance.append(gap(left[i], current))
            margins.append(first_margin(model, ids, a[diff], b[diff]))
        ends.append(current)
        trajectory.append(margins)
    for i in range(changed[0]):
        if energy(distance[i]) != 0:
            raise ValueError("shared prefix mismatch")
    del left
    restored = []
    delta = []
    interventions = {label: [] for label in slices(len(mem))}
    after = []
    norms = []
    for j in range(2):
        # Erase all state including optimizer moments. No other context crosses here.
        model.sync_live_memory_from_init()
        if energy(gap(capture(mem), baseline)):
            raise ValueError("failed blank reset")
        restore(mem, ends[j])
        restored.append(decode(fw, query, live=True))
        if energy(gap(capture(mem), ends[j])):
            raise ValueError("decode mutated live matrices")
        val = first_margin(model, ids, a[diff], b[diff])
        after.append(val)
        delta.append(abs(val - trajectory[j][-1]))
        norms.append(energy(gap(ends[j], baseline)))
        for name, indices in slices(len(mem)).items():
            model.sync_live_memory_from_init()
            restore(mem, blend(ends[j], ends[1 - j], indices))
            interventions[name].append(first_margin(model, ids, a[diff], b[diff]))
    model.sync_live_memory_from_init()
    if max(delta) > 5e-5 or restored != sealed["written"]:
        raise ValueError("replay disagrees with sealed decode")
    if any(abs((1 - 2 * i) * after[i] - sealed["margin"][i]) > 0.003 for i in range(2)):
        raise ValueError("different first-token assessment")
    if first_margin(model, ids, a[diff], b[diff]) != blank:
        raise ValueError("residual live state")
    return dict(
        changed=changed,
        distances=distance,
        norms=norms,
        category=twins[0].category,
        exact=sum(strict(e) == strict(t.answer) for e, t in zip(restored, twins, strict=True)),
        generation_changed=restored[0] != restored[1],
        restored=restored,
        delta=max(delta),
        margins=after,
        trajectory=trajectory,
        substitutions=interventions,
        blank=blank,
    )


def report(rows):
    def difference(pair):
        return pair[0] - pair[1]

    def describe(ns):
        values = list(ns)
        return dict(
            median=median(values),
            positive=sum(x > 0 for x in values),
            negative=sum(x < 0 for x in values),
            zero=sum(x == 0 for x in values),
        )

    if not rows:
        raise ValueError("no rows")
    ratios = []
    for row in rows:
        scale = energy(row["distances"][row["changed"][-1]])
        if scale > 0:
            ratios.append(energy(row["distances"][-1]) / scale)
    return dict(
        pairs=len(rows),
        decoded=2 * len(rows),
        restored_matches_prior_decode=2 * len(rows),
        correctly_decoded=sum(r["exact"] for r in rows),
        complete_pairs=sum(r["exact"] == 2 for r in rows),
        different_decodes=sum(r["generation_changed"] for r in rows),
        max_margin_replay_error=max(r["delta"] for r in rows),
        last_changed_gap=describe(energy(r["distances"][r["changed"][-1]]) for r in rows),
        final_gap=describe(energy(r["distances"][-1]) for r in rows),
        median_fraction_after_suffix=median(ratios) if ratios else None,
        margin_at_last_change=describe(
            r["trajectory"][0][r["changed"][-1]] - r["trajectory"][1][r["changed"][-1]] for r in rows
        ),
        margin_after_suffix=describe(difference(r["margins"]) for r in rows),
        both_preferred=sum(r["margins"][0] > 0 > r["margins"][1] for r in rows),
        shared_bias_larger=sum(abs(sum(r["margins"])) > abs(difference(r["margins"])) for r in rows),
        half_change_removed={
            k: describe((difference(r["margins"]) - difference(r["substitutions"][k])) / 2 for r in rows)
            for k in rows[0]["substitutions"]
        },
    )


def run(tag, threads):
    if not tag.isalnum():
        raise ValueError(tag)
    path = ROOT / "results" / ("visits_" + tag + ".json")
    meta = json.loads(path.read_text("utf8"))
    data = STORE / ("visits_" + tag + ".details.json")
    adapter = STORE / (meta["model"] + ".pt")
    if digest(data) != meta["details"] or digest(adapter) != meta["sha256"]:
        raise ValueError("visits changed")
    target = ROOT / "results" / ("native_signal_" + tag + ".json")
    local = STORE / ("native_signal_" + tag + ".details.json")
    if target.exists() or local.exists():
        raise FileExistsError(tag)
    inputs = suite(meta["seed"], meta["cycles"])
    originals = json.loads(data.read_text("utf8"))
    if not originals or len(originals) != len(inputs):
        raise ValueError("incomplete set")
    for (style, pair), row in zip(inputs, originals, strict=True):
        if (
            style != row["style"]
            or row["question"] != pair[0].question
            or row["events"] != [list(t.events) for t in pair]
            or row["targets"] != [t.answer for t in pair]
        ):
            raise ValueError("different stimuli")
    fw = client_for(str(adapter), threads=threads).fw
    initial = fw.live_digest()
    nbank = len(banks(fw.model))
    start = monotonic()
    samples = []
    groups = defaultdict(list)
    for i, ((style, pair), row) in enumerate(zip(inputs, originals, strict=True), 1):
        sample = dict(style=style, **experiment(fw, pair, row))
        samples.append(sample)
        groups[style].append(sample)
        groups[pair[0].category.split("_")[0]].append(sample)
        if i == 1 or not i % 10:
            print(i, len(inputs), nbank, round(monotonic() - start, 1), flush=True)
    if fw.live_digest() != initial or digest(adapter) != meta["sha256"]:
        raise ValueError("left state behind")
    write_once(local, canonical(samples).encode())
    summary = dict(
        model=meta["model"],
        sha256=meta["sha256"],
        evaluation=digest(path),
        slices=slices(nbank),
        details=digest(local),
        threads=threads,
        all=report(samples),
        groups={k: report(v) for k, v in groups.items()},
        sources={
            s: digest(ROOT / s)
            for s in (
                "native_signal.py",
                "native_probe.py",
                "visit_eval.py",
                "batch_decode.py",
                "visit_course.py",
                "native_train.py",
            )
        },
        elapsed=round(monotonic() - start, 2),
        scope="W1,W2 only after reset. Gap is Frobenius distance between sibling matrices, not semantic recall. The natural decoder receives only the question. First-token diagnostic uses common prefix and compares a known pair. Layer swaps are counterfactual interventions, not a serving strategy. Contributions need not add.",
    )
    write_once(target, (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode())
    print(summary["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))
