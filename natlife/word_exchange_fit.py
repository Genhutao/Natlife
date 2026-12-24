"""Learn how an identical turn changes with its source, role and evidence."""

import json
from collections import Counter, defaultdict
from itertools import product
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .word_axis_cases import probes
from .word_episode_cases import probes as acts
from .word_exchange import (
    CONTEXT,
    LIMIT,
    NAME,
    ORIGINS,
    PARENT,
    SCHEMA,
    Exchange,
    focus,
    inputs,
)
from .word_exchange_cases import held
from .word_exchange_course import label, sample
from .word_focus_fit import (
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    all_examples,
    config,
    digest,
    examples,
    moments,
    normalize,
    prompts,
    signature,
    sounds,
)


def row(t, k, cat, origin, quote):
    y = label(k, cat, origin, quote)
    return (t, *focus(cat, origin, quote), *[v.index(a) for v, a in zip(SCHEMA, y, strict=True)])


def dataset(seed, draws):
    r = Random(seed)
    ban = {
        normalize(t) for t, *_ in [*held(), *acts(), *probes(), *prompts(), *examples(), *all_examples()]
    }
    ban.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    ban.update(normalize(t) for d in (sounds, moments) for v in d.values() for t in v.split("|"))
    items = {}
    for _ in range(draws):
        for t, k in sample(r):
            key = normalize(t)
            if not key or key in ban or len(t) > LIMIT:
                continue
            if key in items and items[key][1] != k:
                items.pop(key)
                ban.add(key)
            else:
                items[key] = (t, k)
    group = defaultdict(list)
    for key, (_, k) in items.items():
        group[k].append(key)
    hold = {a for v in group.values() for a in r.sample(sorted(v), min(100, max(1, len(v) // 10)))}
    pools = defaultdict(list)
    check = []
    for key, (t, k) in items.items():
        name = (
            "none"
            if k == "none"
            else "gesture"
            if k in ("gentle", "lively")
            else "quote"
            if k in ("meow", "bark", "quack")
            else "repair"
            if k == "repair"
            else "read"
            if k in ("heard", "how_many")
            else "do"
        )
        rows = check if key in hold else pools[name]
        actor = r.randrange(2)
        orig = r.choice(ORIGINS)
        if name == "do":
            modes = {(actor, r.choice(ORIGINS), 0), (1 - actor, orig, 0), (actor, "empty", 0)}
        elif name in ("gesture", "quote"):
            modes = {(0, orig, 0), (1, orig, 0), (actor, orig, 1)}
        else:
            modes = {(actor, orig, int(r.random() < 0.12))}
        if r.random() < 0.10:
            modes.add((actor, orig, 1))
        for m in sorted(modes):
            rows.append(row(t, k, *m))
    return pools, check, len(ban)


def pack(rows):
    ids, order = inputs([r[0] for r in rows])
    y = torch.tensor([r[1:] for r in rows])
    return ids, order, y[:, : len(CONTEXT)].float(), y[:, len(CONTEXT) :]


@torch.inference_mode()
def score(m, batch):
    m.eval()
    ids, o, x, y = batch
    correct = []
    sources = []
    for i in range(0, len(ids), 160):
        j = slice(i, i + 160)
        w = int(ids[j].ne(0).sum(1).max())
        z = torch.stack([v.argmax(-1) for v in m(ids[j, :w], o[j, :w], x[j])], -1)
        correct.extend(z.eq(y[j]).all(1).tolist())
        sources.extend(z[:, 1].eq(y[j, 1]).tolist())
    return dict(n=len(y), matched=sum(correct), source=sum(sources))


def dev(m, examples=held):
    errors = []
    by = defaultdict(Counter)
    for (t, k), cat, origin, quoted in product(examples(), (0, 1), ORIGINS, (False, True)):
        y = label(k, cat, origin, quoted)
        got = m.read(t, cat, origin, quoted=quoted)
        z = (got.action, got.source, got.number, got.feeling) if got else ("none",) * 4
        b = by[k]
        b["n"] += 1
        b["matched"] += int(z == y)
        if z != y:
            errors.append([t, cat, origin, quoted, *y, *z])
    return dict(
        by=dict(by),
        n=sum(v["n"] for v in by.values()),
        matched=sum(v["matched"] for v in by.values()),
        errors=errors[:90],
        failures=sorted({e[0] for e in errors}),
    )


def run(seed=59177, steps=2700, draws=1960):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dst.exists():
        raise FileExistsError(ck)
    old = config(PARENT)
    if old["sha256"] != digest(ROOT / "adapters" / (PARENT + ".pt")):
        raise ValueError("parent drift")
    pools, heldout, blocked = dataset(seed, draws)
    weights = dict(quote=12, gesture=15, repair=12, read=16, do=28, none=40)
    rows = []
    batches = []
    for name, n in weights.items():
        batches.append((len(rows), len(rows) + len(pools[name]), n))
        rows.extend(pools[name])
    counts = {k: len(v) for k, v in pools.items()}
    print(len(rows), counts, len(heldout), flush=True)
    ids, o, ctx, y = pack(rows)
    check = pack(heldout)
    m = Exchange.warm()
    opt = torch.optim.AdamW(m.parameters(), lr=0.00115, weight_decay=0.009)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000045)
    start = monotonic()
    logs = []
    for step in range(1, steps + 1):
        m.train()
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in batches])
        w = int(ids[j].ne(0).sum(1).max())
        z = m(ids[j, :w], o[j, :w], ctx[j])
        loss = sum(F.cross_entropy(v, t) for v, t in zip(z, y[j].T, strict=True))
        for v, t in zip(z, y[j].T, strict=True):
            top, idx = v.topk(2, dim=1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            loss = loss + 0.085 * (4.7 + alt - v.gather(1, t[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 675 == 0 or step == steps:
            v = dict(step=step, seconds=round(monotonic() - start, 2), **score(m, check))
            logs.append(v)
            print(v, flush=True)
    with ck.open("xb") as f:
        torch.save(dict(schema=(SCHEMA, CONTEXT), reader=m.state_dict()), f)
    actual = dev(Exchange.load())
    print(actual["matched"], actual["n"], actual["failures"], flush=True)
    files = (
        "word_exchange.py",
        "word_exchange_course.py",
        "word_exchange_cases.py",
        "word_exchange_fit.py",
        "word_axis_cases.py",
    )
    report = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        counts=counts,
        training=len(rows),
        blocked=blocked,
        parameters=sum(p.numel() for p in m.parameters()),
        sha256=digest(ck),
        parent=old["sha256"],
        sources={**old["sources"], **{k: digest(ROOT / k) for k in files}},
        inputs=signature(rows),
        history=logs,
        development=actual,
        scope="Development phrases in 20 counterfactual contexts including quoted and live inputs. Other heads may still interpret an abstention. Pretraining may include overlapping phrases.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    run()
