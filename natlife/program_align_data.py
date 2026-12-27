"""Old teaching split only. Nothing from evaluation labels or generated test cases."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import torch
from torch.nn import functional as F

from .program_actions import Invalid
from .program_actions_run import hashed
from .program_align import draft_tensor, tree_tensor
from .program_binder import context_ids, pad, trace, vector


@dataclass
class Sample:
    forms: tuple
    target: torch.Tensor
    states: torch.Tensor
    shadow: torch.Tensor


def prefix_states(states, targets, tags, actions):
    previous = [1, *targets[:-1].tolist()]
    return torch.tensor(
        [
            context_ids(st, act, tags, actions)
            for st, act in zip(states, previous, strict=True)
        ],
        dtype=torch.long,
    )


def labels(target, draft):
    """Supervise contiguous action matches, with class zero for a missing counterpart."""

    def keys(tree):
        return [(int(field), int(action)) for action, field in tree[:, :2].tolist()]

    gold = torch.zeros(len(target), dtype=torch.long)
    for a, b, size in SequenceMatcher(
        None, keys(target), keys(draft), autojunk=False
    ).get_matching_blocks():
        if size:
            gold[a : a + size] = torch.arange(b + 1, b + size + 1)
    return gold


def collect(train, shadow, writer, seed, limit, check=lambda: None):
    """Merge equivalent spellings by canonical AST, never by task family alone."""
    by_source = defaultdict(list)
    for q, s, _ in train:
        by_source[s].append(q)
    forms = defaultdict(list)
    sources = {}
    for i, (s, texts) in enumerate(by_source.items()):
        if i % 100 == 0:
            check()
        try:
            code = trace(s)[0]
        except Invalid:
            continue
        key = hashed(code)
        forms[key].extend(texts)
        sources.setdefault(key, s)
    if forms.keys() != shadow.keys():
        raise ValueError("shadow rows do not match accepted course")
    for key, (question, _) in shadow.items():
        if question not in forms[key]:
            raise ValueError("shadow question is not a verified variant")
    selected = sorted(forms, key=lambda k: hashed([seed, k]))[:limit]
    if not selected:
        raise ValueError("empty training selection")
    rows = []
    for i, key in enumerate(selected):
        if i % 25 == 0:
            check()
        code, target, states = tree_tensor(sources[key], writer.tags, writer.actions)
        if hashed(code) != key:
            raise ValueError("canonical drift")
        context = prefix_states(states, target[:, 0], writer.tags, writer.actions)
        draft = draft_tensor(shadow[key][1], writer.tags, writer.actions)
        rows.append(Sample(tuple(dict.fromkeys(forms[key])), target, context, draft))
    return rows, {
        "available": len(forms),
        "selected": len(rows),
        "selection": hashed(selected),
        "positions": sum(len(s.target) for s in rows),
        "multiple_forms": sum(len(s.forms) > 1 for s in rows),
        "missing_shadow": sum(int(s.shadow[0, 0] == 1) for s in rows),
    }


def pairs(rows):
    """Use nearby training derivations for realistic insertion/deletion contrasts."""
    pools = defaultdict(list)
    for i, sample in enumerate(rows):
        pools[int(sample.target[0, 0])].append(i)
    out = [[] for _ in rows]
    for group in pools.values():
        group.sort(key=lambda i: rows[i].target[:, 0].tolist())
        for j, i in enumerate(group):
            out[i] = [k for k in group[max(0, j - 2) : j + 3] if k != i]
    return out


def views(forms, rng):
    return rng.sample(forms, 2) if len(forms) > 1 else (forms[0], forms[0])


def batches(rows, vocab, rng, batch):
    neighbors = pairs(rows)
    order = sorted(
        range(len(rows)), key=lambda i: len(rows[i].target) + rng.randrange(20)
    )
    packs = [order[i : i + batch] for i in range(0, len(order), batch)]
    rng.shuffle(packs)
    for indexes in packs:
        primary, alternate, states, drafts, gold = [], [], [], [], []
        for i in indexes:
            row = rows[i]
            a, b = views(row.forms, rng)
            primary.append(vector(a, vocab))
            alternate.append(vector(b, vocab))
            states.append(row.states)
            chance = rng.random()
            if chance < 0.50:
                draft = row.shadow
            elif chance < 0.9 and neighbors[i]:
                draft = rows[rng.choice(neighbors[i])].target
            else:
                draft = row.target
            drafts.append(draft)
            gold.append(labels(row.target, draft))
        x = pad(states)
        y = pad(gold).masked_fill(x[:, :, 0].eq(0), -1)
        yield pad(primary), pad(alternate), x, pad(drafts), y


@torch.no_grad()
def frozen_features(parent, x, states):
    """Same pre-decision state as the repair GRU, with no teacher facts in its input."""
    context = parent.context(states)
    request = parent.repair.describe(parent.question(x))
    task = parent.repair.task(request.probabilities())[:, None].expand(
        -1, states.size(1), -1
    )
    flow = parent.repair.flow(torch.cat((context, task), dim=2))[0]
    return context, parent.repair.norm(flow)


def objective(parent, head, batch):
    x, alt, states, draft, y = batch
    with torch.no_grad():
        draft_context = parent.context(draft[:, :, :4])
    memory = head.prepare(draft, draft_context)
    scores = [
        head.scores(memory, states, *frozen_features(parent, question, states))
        for question in (x, alt)
    ]
    valid = y.ge(0)
    moving = y.gt(0) & y.ne(torch.arange(1, y.size(1) + 1, device=y.device))
    weights = valid.float() + 1.5 * moving + 0.5 * y.eq(0)
    ce = [
        F.cross_entropy(s.transpose(1, 2), y, ignore_index=-1, reduction="none")
        for s in scores
    ]
    agreement = (scores[0].softmax(-1) - scores[1].softmax(-1)).square().sum(-1)
    loss = (
        ((ce[0] + ce[1]) * 0.5 + 0.12 * agreement) * weights
    ).sum() / weights.sum().clamp_min(1)
    with torch.no_grad():
        z = scores[0].argmax(-1)
        hit = z.eq(y)
        stats = [
            valid.sum(),
            hit.sum(),
            moving.sum(),
            (hit & moving).sum(),
            (y.eq(0) & valid).sum(),
            (hit & y.eq(0)).sum(),
        ]
    return loss, torch.stack(stats)
