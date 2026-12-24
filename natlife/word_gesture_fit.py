"""Train directional scene attention on swapped utterances and recent interactions."""

import json
from collections import Counter, defaultdict
from itertools import product
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .role_goal_plan import Speller, vector
from .word_exchange_cases import held as exchange_held
from .word_exchange_fit import (
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    acts,
    all_examples,
    config,
    digest,
    examples,
    normalize,
    probes,
    prompts,
    signature,
)
from .word_gesture import (
    CONTEXT,
    KIND,
    LIMIT,
    NAME,
    PARENT,
    SCHEMA,
    SPEECH,
    WHO,
    Gesture,
    Reader,
    inputs,
)
from .word_gesture_cases import held
from .word_gesture_course import gestures
from .word_gesture_lines import phrases

CONDITIONS = [("none", "none", "ordinary"), ("none", "none", "cat")] + [
    (k, w, "cat") for k in KIND[1:] for w in WHO[1:] if k != "toy" or w == "user"
]


def label(key, ctx):
    kind, who, role = ctx
    if key == "none" or role != "cat":
        return "other", "none", "none"
    if key == "stop":
        return "stop", "none", "none"
    if key.startswith("recall_"):
        k = key.split("_")[1]
        if k == "none":
            k = kind
        return "recall", k, "none"
    if key.startswith("turn_") or key == "reverse":
        if kind in ("none", "toy"):
            return "other", "none", "none"
        new = ("actor" if who == "user" else "user") if key == "reverse" else key.split("_")[1]
        return ("same" if new == who else "reverse"), kind, new
    owner, k = key.split("_")
    return "act", k, owner


def dataset(seed, draws):
    r = Random(seed)
    skip = {
        normalize(t)
        for t, *_ in [
            *held(),
            *acts(),
            *examples(),
            *all_examples(),
            *probes(),
            *prompts(),
            *exchange_held(),
        ]
    }
    skip.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    table = {}
    for _ in range(draws):
        for t, k in gestures(r):
            h = normalize(t)
            if not h or h in skip or len(t) > LIMIT:
                continue
            if h in table and table[h][1] != k:
                table.pop(h)
                skip.add(h)
            else:
                table[h] = (t, k)
    split = set(r.sample(sorted(table), 1300))
    train = defaultdict(list)
    val = []
    for h, (t, k) in table.items():
        group = (
            "turn"
            if k == "reverse" or k.startswith("turn_")
            else "read"
            if k.startswith("recall")
            else "stop"
            if k == "stop"
            else "other"
            if k == "none"
            else "act"
        )
        rows = val if h in split else train[group]
        ids = {r.randrange(1, len(CONDITIONS))}
        if r.random() < 0.18:
            ids.add(0)
        if r.random() < 0.24:
            ids.add(1)
        if group == "turn":
            ids.update(r.sample(range(2, len(CONDITIONS)), 4))
        for i in sorted(ids):
            y = label(k, CONDITIONS[i])
            rows.append((t, i, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)]))
    return train, val, len(skip)


def pack(rows):
    x, o = inputs([r[0] for r in rows])
    y = torch.tensor([r[1:] for r in rows])
    return x, o, vector(CONDITIONS, CONTEXT)[y[:, 0]], y[:, 1:]


@torch.no_grad()
def check(m, part):
    m.eval()
    x, o, c, y = part
    right = 0
    for i in range(0, len(y), 168):
        j = slice(i, i + 168)
        w = int(x[j].ne(0).sum(1).max())
        z = torch.stack([u.argmax(1) for u in m(x[j, :w], o[j, :w], c[j])], 1)
        right += int(z.eq(y[j]).all(1).sum())
    return dict(n=len(y), right=right)


def voice():
    d = phrases()
    assert set(d) == set(SPEECH[0])
    rows = list(product(*SPEECH))
    text = [d[k][SPEECH[1].index(v)] for k, v in rows]
    letters = ("", *sorted(set("".join(text))))
    w = max(map(len, text)) + 1
    x = vector(rows, SPEECH)
    y = torch.tensor([[letters.index(c) for c in t] + [0] * (w - len(t)) for t in text])
    m = Speller(SPEECH, w, letters)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0045)
    for step in range(640):
        loss = F.cross_entropy(m(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 and float(loss.detach()) < 0.00095:
            break
    if any(m.spell(key) != t for key, t in zip(rows, text, strict=True)):
        raise RuntimeError("wording")
    return m, (w, letters)


def develop(m):
    stats = defaultdict(Counter)
    errors = []
    for (text, kind), ctx in product(held(), CONDITIONS):
        y = label(kind, ctx)
        z = m.link(text, ctx)
        got = (z.act, z.kind, z.speaker) if z else ("other", "none", "none")
        stats[kind].update(n=1, matched=int(y == got))
        if got != y:
            errors.append((text, ctx, y, got))
    return dict(
        right=sum(r["matched"] for r in stats.values()),
        n=sum(r["n"] for r in stats.values()),
        by=dict(stats),
        errors=errors[:40],
        failed=sorted({row[0] for row in errors}),
    )


def train(seed=15759, steps=2890, draws=2040):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dst.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    if cfg["sha256"] != digest(ROOT / "adapters" / (PARENT + ".pt")):
        raise ValueError("parent drift")
    parts, val, blocked = dataset(seed, draws)
    rows = []
    ranges = []
    for k, n in dict(turn=32, read=15, stop=12, act=37, other=35).items():
        ranges.append((len(rows), len(rows) + len(parts[k]), n))
        rows.extend(parts[k])
    counts = {k: len(v) for k, v in parts.items()}
    print(counts, len(val), flush=True)
    m = Reader.warm()
    x, o, c, y = pack(rows)
    test = pack(val)
    start = monotonic()
    logs = []
    opt = torch.optim.AdamW(m.parameters(), lr=0.00116, weight_decay=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    for step in range(1, steps + 1):
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in ranges])
        m.train()
        w = int(x[j].ne(0).sum(1).max())
        z = m(x[j, :w], o[j, :w], c[j])
        loss = sum(F.cross_entropy(v, t) for v, t in zip(z, y[j].T, strict=True))
        for v, t in zip(z, y[j].T, strict=True):
            top, idx = v.topk(2, dim=1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            loss = loss + 0.08 * (4.8 + alt - v.gather(1, t[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step in (1, steps) or step % 700 == 0:
            event = dict(step=step, seconds=round(monotonic() - start, 2), **check(m, test))
            print(event, flush=True)
            logs.append(event)
    say, metadata = voice()
    with ck.open("xb") as f:
        torch.save(
            dict(
                format=(SCHEMA, CONTEXT, SPEECH),
                net=m.state_dict(),
                voice=say.state_dict(),
                dictionary=metadata,
            ),
            f,
        )
    result = develop(Gesture.load().net)
    print(result["right"], result["n"], result["failed"], flush=True)
    report = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        training=len(rows),
        counts=counts,
        blocked=blocked,
        params=sum(p.numel() for p in m.parameters()),
        voice=sum(p.numel() for p in say.parameters()),
        sha256=digest(ck),
        parent=cfg["sha256"],
        inputs=signature(rows),
        sources={
            **cfg["sources"],
            **{
                s: digest(ROOT / s)
                for s in (
                    "word_gesture.py",
                    "word_gesture_cases.py",
                    "word_gesture_course.py",
                    "word_gesture_fit.py",
                    "word_gesture_lines.py",
                )
            },
        },
        history=logs,
        development=result,
        scope="Role-scene attribution and contextual direction. Multiple contexts per development expression, same-role only. Not a test of open language generation.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
