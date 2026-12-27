"""Construct paired teaching views and train a causal, text-only intervention.

The exact divergence index and the lexical edits are auxiliary *targets*. The
model never receives these annotations in encode() or forward().
"""

from __future__ import annotations

from difflib import SequenceMatcher
from random import Random
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .program_align_cues_course import teaching_pairs
from .program_align_language_data import hide
from .program_align_language_data import prepare as prior_course
from .program_binder import pad, sentence, trace, vector
from .program_reason import weighted_loss


class Pair(NamedTuple):
    left: int
    right: int
    x: torch.Tensor
    y: torch.Tensor
    pivot: int
    first: torch.Tensor
    second: torch.Tensor
    axis: int


def divergence(a, b):
    if a[4] == b[4]:
        raise ValueError("two distinct derivations required")
    end = min(len(a[2]), len(b[2]))
    unequal = a[2][:end].ne(b[2][:end]).nonzero()
    if not unequal.numel():
        raise ValueError("no action divergence")
    t = int(unequal[0, 0])
    if not torch.equal(a[1][: t + 1], b[1][: t + 1]):
        raise ValueError("different causal contexts before first divergence")
    if a[3][t] <= 1 or b[3][t] <= 1:
        raise ValueError("unmarked training fork")
    return t


def differences(x, y):
    """Keep only sufficiently aligned text. No forcing an arbitrary edit target."""
    a, b = x[:, 0].tolist(), y[:, 0].tolist()
    first = torch.ones(len(x), dtype=torch.bool)
    second = torch.ones(len(y), dtype=torch.bool)
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    for i, j, n in matcher.get_matching_blocks():
        first[i : i + n] = False
        second[j : j + n] = False
    if matcher.ratio() < 0.65 or not (first.any() and second.any()):
        first.zero_()
        second.zero_()
    return first, second


def paired(a, b, x, y, axis):
    pivot = divergence(a, b)
    first, second = differences(x, y)
    return Pair(a[4], b[4], x, y, pivot, first, second, axis)


def legacy(rows, rng):
    """Retain every program once. Adjacent paths often share a long AST prefix."""
    if len(rows) % 2:
        raise ValueError("legacy pairing expects an even number of programs")
    order = sorted(rows, key=lambda r: r[2].tolist())
    if rng.randrange(2):
        order = order[1:] + order[:1]
    result = []
    for a, b in zip(order[::2], order[1::2], strict=True):
        i = rng.randrange(len(a[0]))
        j = i if i < len(b[0]) else rng.randrange(len(b[0]))
        result.append(paired(a, b, a[0][i], b[0][j], -1))
    return result


def package(writer, meta, seed, epochs):
    data = prior_course(writer, meta, seed)
    examples, sources, stats = teaching_pairs(seed, epochs)
    rows = data["rows"]
    by_path = {tuple(row[2].tolist()): row for row in rows}
    if len(by_path) != len(rows):
        raise ValueError("duplicate teaching derivation")
    by_plan = {}
    for plan, src in sources.items():
        events = trace(src)[1]
        # Match complete teaching derivations. Unsupported or unseen labels are
        # never remapped to the nearest known program.
        key = tuple(writer.actions[event[2]] for event in events)
        by_plan[plan] = by_path[key]
    if len({r[4] for r in by_plan.values()}) != len(sources):
        raise ValueError("program identity drift")
    terms = {c for row in examples for q in row[2:4] for c in sentence(q)}
    extra = sorted(terms - writer.vocab.keys())
    words = {
        **writer.vocab,
        **{c: len(writer.vocab) + 2 + i for i, c in enumerate(extra)},
    }
    views = []
    coverage = 0
    for a, b, q, p, axis in examples:
        x, y = vector(q, words), vector(p, words)
        if torch.equal(x, y):
            raise ValueError("normalized pair collapse")
        pair = paired(by_plan[a], by_plan[b], x, y, axis)
        coverage += bool(pair.first.any())
        views.append(pair)
    width = stats["groups"]
    data["curriculum"] = [views[i : i + width] for i in range(0, len(views), width)]
    data["extra"] = extra
    data["stats"]["minimal_pairs"] = {
        **stats,
        "char_extensions": len(extra),
        "aligned_pairs": coverage,
        "coverage": "New text only. Every target is a complete previously taught derivation.",
    }
    # Drop large auxiliary tensors which are unnecessary for causal training.
    for k in ("drafts", "attributes", "positive", "pairs"):
        data.pop(k)
    return data


def batches(data, epoch, count, rng):
    rows = data["rows"]
    old = legacy(rows, rng)
    ordered = old + data["curriculum"][epoch]
    rng.shuffle(ordered)
    ordered.sort(
        key=lambda p: (
            max(len(rows[p.left][2]), len(rows[p.right][2])) + rng.randrange(24)
        )
    )
    packs = [ordered[i : i + count] for i in range(0, len(ordered), count)]
    rng.shuffle(packs)
    yield from packs


def tensors(rows, pairs):
    ids = [p.left for p in pairs] + [p.right for p in pairs]
    x = pad([p.x for p in pairs] + [p.y for p in pairs])
    observed = pad([p.first for p in pairs] + [p.second for p in pairs])
    t = torch.tensor([p.pivot for p in pairs] * 2)
    states, y, marks = [pad([rows[i][k] for i in ids]) for k in (1, 2, 3)]
    return x, states, y, marks, t, observed


def objective(net, data, pairs, rng):
    x, states, y, marks, t, observed = tensors(data["rows"], pairs)
    if rng.random() < 0.5:
        # Never hide a marked distinguishing phrase while supervising its location.
        dirty = hide(x, span_rate=0.017, phrase_rate=0.25)
        reveal = F.max_pool1d(observed[:, None].float(), 7, 1, 3).squeeze(1).bool()
        x = torch.where(reveal[:, :, None], x, dirty)
    ids = torch.arange(len(x))
    parent, cues = net.encode(x, mode="draft")
    with torch.no_grad():
        old, _ = net.frozen(parent, states)
        context = net.frozen.context(states)
    query = net.head.decisions(context, states)[0]
    delta, weights = net.head.score(cues, query)
    scores = old + delta
    truth = y[ids, t]
    alternative = truth.roll(len(pairs))
    if (truth == alternative).any():
        raise ValueError("paired targets no longer differ")
    delta_gap = delta[ids, t, truth] - delta[ids, t, alternative]
    # Compare *paired* changes to the same two action logits, canceling a
    # prefix-only bias. Also train both individual directions under the parent.
    gap = scores[ids, t, truth] - scores[ids, t, alternative]
    preference = F.softplus(1.4 - gap).mean()
    flip = F.softplus(1.0 - (delta_gap + delta_gap.roll(len(pairs)))).mean()
    visible = observed.any(1)
    mass = (weights[ids, t] * observed).sum(1)
    focus = (-mass.clamp_min(1e-8).log() * visible).sum() / visible.sum().clamp_min(1)
    generate = weighted_loss(scores, y, marks.float())
    drift = (delta.square().mean(-1) * y.ne(0)).sum() / y.ne(0).sum()
    loss = generate + 0.10 * preference + 0.045 * flip + 0.028 * focus + 0.001 * drift
    with torch.no_grad():
        passed = scores[ids, t].argmax(-1).eq(truth)
        parent_hit = old[ids, t].argmax(-1).eq(truth)
        stats = torch.stack(
            (
                visible.sum(),
                (mass * visible).sum(),
                parent_hit.sum(),
                passed.sum(),
                (passed & passed.roll(len(pairs))).sum() / 2,
            )
        )
    return loss, stats


@torch.inference_mode()
def diagnose(net, rows, seed):
    """Reference-prefix diagnostics on held old views, never execution feedback."""
    pairs = legacy(rows, Random(seed))
    lookup = {r[4]: r for r in rows}
    stats = dict.fromkeys(
        (
            "directions",
            "paired",
            "parent",
            "adapted",
            "both",
            "visible",
            "old_both",
            "ablated",
            "swapped",
            "cue_mass",
            "chance_mass",
        ),
        0,
    )
    for start in range(0, len(pairs), 4):
        pack = pairs[start : start + 4]
        x, states, y, _marks, t, observed = tensors(lookup, pack)
        ix = torch.arange(len(x))
        gold = y[ix, t]
        prior, evidence = net.encode(x)
        old = net.frozen(prior, states)[0][ix, t]
        q = net.head.decisions(net.frozen.context(states), states)[0][ix, t, None]
        step = len(pack)
        residual, attention = net.head.score(evidence, q)
        shadow = tuple(v.roll(step, 0) for v in evidence)
        alternate = net.head.score(shadow, q)[0][:, 0]
        valid = observed.any(1)
        hidden = x.clone()
        hidden[:, :, 0].masked_fill_(observed, 1)
        for n in (2, 3, 4):
            overlap = F.pad(observed, (0, n - 1)).unfold(1, n, 1).any(-1)
            hidden[:, :, n - 1].masked_fill_(overlap, 0)
        m = net.head.evidence(hidden, net.frozen.engine.words(net.parent_ids(hidden)))
        covered = net.head.score(m, q)[0][:, 0]
        hit = (old + residual[:, 0]).argmax(-1).eq(gold)
        parent_hit = old.argmax(-1).eq(gold)
        stats["directions"] += len(x)
        stats["paired"] += step
        stats["parent"] += int(parent_hit.sum())
        stats["adapted"] += int(hit.sum())
        stats["both"] += int((hit[:step] & hit[step:]).sum())
        stats["old_both"] += int((parent_hit[:step] & parent_hit[step:]).sum())
        stats["visible"] += int(valid.sum())
        stats["ablated"] += int((old + covered).argmax(-1).eq(gold).sum())
        stats["swapped"] += int((old + alternate).argmax(-1).eq(gold).sum())
        stats["cue_mass"] += float((attention[:, 0] * observed).sum())
        stats["chance_mass"] += float((observed.sum(1) / x[:, :, 0].ne(0).sum(1)).sum())
    for key in ("cue_mass", "chance_mass"):
        stats[key] = round(stats[key] / max(1, stats["visible"]), 6)
    return stats
