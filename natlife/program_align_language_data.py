"""Verified teaching data and masked multi-view objectives. No evaluation imports."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .program_actions_run import hashed
from .program_binder import pad
from .program_reason import weighted_loss
from .program_reason_data import compile_course
from .program_rephrase_course import training


def hide(x, *, span_rate, phrase_rate, generator=None):
    """Mask characters and every n-gram covering them. Never turn a pad into a token."""
    valid = x[:, :, 0].ne(0)
    draw = lambda: torch.rand(valid.shape, generator=generator, device=x.device)
    centers = (draw() < span_rate) & valid
    masked = F.max_pool1d(centers[:, None].float(), 3, 1, 1).squeeze(1).bool() & valid
    masked[:, 0] = False
    y = x.clone()
    y[:, :, 0].masked_fill_(masked, 1)
    for n in (2, 3, 4):
        covered = F.pad(masked, (0, n - 1)).unfold(1, n, 1).any(-1)
        y[:, :, n - 1].masked_fill_(covered | (draw() < phrase_rate), 0)
    return y


def hold_views(rows, seed, count=256):
    """Hold one genuinely different vector per selected group out of the new fit only."""
    rng = Random(seed)

    def identity(vector):
        return sha256(vector.contiguous().numpy().tobytes()).digest()

    owners = Counter()
    for forms, *_ in rows:
        owners.update({identity(q) for q in forms})
    order = list(range(len(rows)))
    rng.shuffle(order)
    monitor = []
    for index in order:
        forms, states, y, marks, i = rows[index]
        if len(forms) < 3:
            continue
        available = [q for q in forms if owners[identity(q)] == 1]
        if not available:
            continue
        chosen = rng.choice(available)
        keep = [q for q in forms if not torch.equal(q, chosen)]
        if len(keep) < 2 or all(torch.equal(keep[0], q) for q in keep[1:]):
            continue
        forms[:] = keep
        monitor.append(([chosen], states, y, marks, i))
        if len(monitor) == count:
            break
    if len(monitor) != count:
        raise ValueError("not enough distinct course descriptions")
    return monitor


def prepare(writer, meta, seed):
    spec = meta["manifest"]
    train, info = training(spec["seed"], spec["copies"])
    if info != spec:
        raise ValueError("training course changed")
    data = compile_course(train, info)
    del train
    for key in (
        "programs",
        "positions",
        "inputs",
        "semantic_digest",
        "positives",
        "actions",
        "fields",
    ):
        if data["stats"][key] != meta["training"][key]:
            raise ValueError("teacher labels changed: " + key)
    if any(data["spec"][k] != getattr(writer, k) for k in ("tags", "vocab", "symbols")):
        raise ValueError("mixed course no longer matches the frozen writer")
    if {k: frozenset(v) for k, v in data["spec"]["options"].items()} != writer.slots:
        raise ValueError("grammar drift")
    data["monitor"] = hold_views(data["rows"], seed)
    data["stats"]["monitor"] = {
        "rows": len(data["monitor"]),
        "selection": hashed([(r[4], r[0][0].tolist()) for r in data["monitor"]]),
        "fitting_inputs": sum(len(r[0]) for r in data["rows"]),
        "scope": "New language parameters only. The frozen writer saw these descriptions.",
    }
    return data


def groups(rows, size, rng, *, hard=False):
    rows = list(rows)
    rng.shuffle(rows)
    if hard:
        # Natural negatives share long action prefixes but differ at later decisions.
        rows.sort(key=lambda r: r[2].tolist())
    else:
        rows.sort(key=lambda r: len(r[2]) + rng.randrange(45))
    chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
    rng.shuffle(chunks)
    return chunks


def text_views(packs, rng):
    first, second = [], []
    for forms, *_ in packs:
        a, b = rng.sample(forms, 2) if len(forms) >= 2 else (forms[0], forms[0])
        first.append(a)
        second.append(b)
    return pad(first), pad(second)


def language(net, inputs, *, teacher=False):
    """The old token projection and reader are frozen shared representation targets."""
    engine = net.engine
    embeddings = engine.words.raw(inputs) if teacher else engine.words(inputs)
    mask = inputs[:, :, 0].eq(0)
    words = embeddings.sum(2)
    question = net.language(words, mask)
    local = engine.local(words)
    value = engine.text(local).chunk(2, dim=-1)[1]
    scores = engine.pool(local).transpose(1, 2).masked_fill(mask[:, None], -torch.inf)
    summary = engine.reduce((scores.softmax(-1) @ value).flatten(1))
    return question, summary


def contrast(a, b):
    left = F.normalize(a.flatten(1))
    right = F.normalize(b.flatten(1))
    logits = (left @ right.T) / 0.08
    ids = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(logits, ids) + F.cross_entropy(logits.T, ids)) * 0.5


def pretrain(net, data, pack, rng):
    x, other = text_views(pack, rng)
    ids = [r[4] for r in pack]
    with torch.no_grad():
        target_q, target_s = language(net, other, teacher=True)
        code = net.read_program(pad([data["drafts"][i] for i in ids]))
    if rng.random() < 0.75:
        x = hide(x, span_rate=0.035, phrase_rate=0.40)
    q, summary = language(net, x)
    paired = (1 - F.cosine_similarity(q, target_q, dim=-1)).mean()
    pooled = (1 - F.cosine_similarity(summary, target_s, dim=-1)).mean()
    lexical = contrast(q, target_q)
    syntax = contrast(q, code)
    # Gold operation/use/guard features are consumed exclusively by this loss.
    concepts = F.binary_cross_entropy_with_logits(
        net.meaning(q.flatten(1)), data["attributes"][ids], pos_weight=data["positive"]
    )
    return paired + 0.55 * pooled + 0.16 * lexical + 0.12 * syntax + 0.15 * concepts


def draft_scores(net, x, states):
    return net(net.encode(x, mode="draft"), states)[0]


def tune(net, pack, rng):
    x, other = text_views(pack, rng)
    states, y, marks = [pad([r[k] for r in pack]) for k in (1, 2, 3)]
    if rng.random() < 0.7:
        x = hide(x, span_rate=0.023, phrase_rate=0.32)
    logits = draft_scores(net, x, states)
    with torch.no_grad():
        anchor = language(net, other, teacher=True)[0]
    q = net.question(x)
    consistency = (1 - F.cosine_similarity(q, anchor, dim=-1)).mean()
    return weighted_loss(logits, y, marks.float()) + 0.10 * consistency


@torch.inference_mode()
def monitor(net, rows, seed):
    generator = torch.Generator().manual_seed(seed)
    summary = {
        "positions": 0,
        "forks": 0,
        "clean": 0,
        "masked": 0,
        "clean_forks": 0,
        "masked_forks": 0,
    }
    for pack in groups(rows, 8, Random(seed)):
        x = pad([r[0][0] for r in pack])
        states, y, marks = [pad([r[k] for r in pack]) for k in (1, 2, 3)]
        masked = hide(x, span_rate=0.035, phrase_rate=0.4, generator=generator)
        summary["positions"] += int(y.ne(0).sum())
        summary["forks"] += int(marks.gt(1).sum())
        for name, view in (("clean", x), ("masked", masked)):
            hit = draft_scores(net, view, states).argmax(-1).eq(y)
            summary[name] += int((hit & y.ne(0)).sum())
            summary[name + "_forks"] += int((hit & marks.gt(1)).sum())
    return summary
