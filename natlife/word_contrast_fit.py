"""Train joint event and scope attention with old and new domains interleaved."""

import json
from collections import Counter, defaultdict
from itertools import product
from random import Random

import torch
import torch.nn.functional as F

from .role_goal_plan import vector
from .word_contrast import (
    CONTEXT,
    LIMIT,
    NAME,
    PARENT,
    SCHEMA,
    TAGS,
    WORDS,
    Bound,
    Contrast,
    Speller,
    inputs,
)
from .word_contrast_cases import items
from .word_contrast_course import contrast
from .word_gesture import Gesture
from .word_gesture_brief import short
from .word_gesture_fit import (
    CONDITIONS,
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    acts,
    all_examples,
    config,
    digest,
    examples,
    exchange_held,
    held,
    label,
    normalize,
    probes,
    prompts,
    signature,
)
from .word_gesture_lines import phrases
from .word_gesture_more import more


def target(key, ctx):
    if ctx[2] == "cat":
        if key.startswith("refocus_"):
            return "refocus", key.split("_")[1], "none"
        if key == "listen":
            return "listen", "none", "none"
    return label(key, ctx)


def data(seed, n):
    r = Random(seed)
    exclude = {
        normalize(t)
        for t, *_ in [
            *held(),
            *acts(),
            *examples(),
            *all_examples(),
            *probes(),
            *prompts(),
            *exchange_held(),
            *items(),
        ]
    }
    exclude.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    table = {}

    def add(t, l, z, key, g):
        h = normalize(t)
        if not h or h in exclude or len(t) > LIMIT:
            return
        if h in table and table[h][3] != key:
            table.pop(h)
            exclude.add(h)
        else:
            table[h] = (t, l, z, key, g)

    for _ in range(n):
        for t, l, z, k in contrast(r):
            add(t, l, z, k, "joint" if z else "single")
    for _ in range(920):
        for gen in [more, short]:
            for t, k in gen(r):
                add(t, 0, 0, k, "turn" if k.startswith("turn_") or k == "reverse" else "old")
    groups = defaultdict(list)
    for t, l, z, k, g in table.values():
        js = {r.randrange(1, len(CONDITIONS))}
        if r.random() < 0.24:
            js.add(1)
        if r.random() < 0.15:
            js.add(0)
        if g == "turn":
            js.update(r.sample(range(2, len(CONDITIONS)), 3))
        for j in sorted(js):
            y = target(k, CONDITIONS[j])
            groups[g].append((t, l, z, j, *[col.index(s) for col, s in zip(SCHEMA, y, strict=True)]))
    return groups


def pack(rows):
    x, o = inputs([r[0] for r in rows])
    y = torch.tensor([r[1:] for r in rows])
    pos = torch.arange(x.shape[1])[None, :]
    tags = torch.where((pos >= y[:, :1]) & (pos < y[:, 1:2]), 1, 2)
    tags = tags.masked_fill(y[:, 1:2].eq(0), 0).masked_fill(x.eq(0), -1)
    return x, o, vector(CONDITIONS, CONTEXT)[y[:, 2]], y[:, 3:], tags


def speech():
    d = phrases()
    d["listen"] = (
        "（轻轻挨着你坐下来）嗯，你慢慢说。",
        "喵，我听着呢。（耳朵朝你转过来）",
        "（在你身边安静地趴好）你说，我在。",
    )
    keys = list(product(*WORDS))
    lines = [d[k][WORDS[1].index(v)] for k, v in keys]
    vocab = ("", *sorted(set("".join(lines))))
    w = max(map(len, lines)) + 1
    x = vector(keys, WORDS)
    y = torch.tensor([[vocab.index(c) for c in t] + [0] * (w - len(t)) for t in lines])
    net = Speller(WORDS, w, vocab)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0045)
    for step in range(700):
        loss = F.cross_entropy(net(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 and float(loss.detach()) < 0.00092:
            break
    if any(net.spell(k) != t for k, t in zip(keys, lines, strict=True)):
        raise RuntimeError("voice")
    return net, (w, vocab)


def score(m, cases):
    counts = defaultdict(Counter)
    errors = []
    for text, k, span in cases:
        for ctx in CONDITIONS:
            y = target(k, ctx)
            t = m.link(text, ctx)
            got = (t.act, t.kind, t.speaker) if t else ("other", "none", "none")
            stats = counts[k]
            stats.update(
                total=1, right=int(got == y), spurious=int(got[0] != "other" and y[0] == "other")
            )
            if span and ctx[2] == "cat" and y[0] != "other":
                form = "".join(c for c, j in zip(text, getattr(t, "focus", ())) if j == 1)
                stats.update(parts=1, part_right=int(normalize(form) == normalize(span)))
            if ctx == CONDITIONS[1] and got != y:
                errors.append((text, y, got))
    return dict(total=sum(counts.values(), Counter()), by=counts, errors=errors)


def train(seed=97513, steps=3250, draws=3350):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    groups = data(seed, draws)
    net = Bound.warm()
    rows = []
    regions = []
    for k, n in dict(old=43, turn=17, joint=38, single=26).items():
        rows.extend(groups[k])
        regions.append((len(rows) - len(groups[k]), len(rows), n))
    print("data", len(rows), flush=True)
    x, o, c, y, tags = pack(rows)
    opt = torch.optim.AdamW(
        [
            dict(params=net.relevance.parameters(), lr=0.002),
            dict(
                params=[v for name, v in net.named_parameters() if not name.startswith("relevance.")],
                lr=0.00072,
            ),
        ],
        weight_decay=0.008,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000031)
    net.train()
    for step in range(1, steps + 1):
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in regions])
        w = int(x[j].ne(0).sum(1).max())
        *z, tag = net(x[j, :w], o[j, :w], c[j])
        loss = 1.2 * F.cross_entropy(tag.transpose(1, 2), tags[j, :w], ignore_index=-1)
        for v, t in zip(z, y[j].T, strict=True):
            pos = v.gather(1, t[:, None])[:, 0]
            alt = v.masked_fill(F.one_hot(t, v.shape[1]).bool(), -1e4).amax(1)
            loss = loss + F.cross_entropy(v, t) + 0.055 * (4.8 + alt - pos).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == steps:
            print(step, float(loss.detach()), flush=True)
    say, metadata = speech()
    with ck.open("xb") as f:
        torch.save(
            dict(
                format=(SCHEMA, CONTEXT, WORDS, TAGS),
                net=net.state_dict(),
                voice=say.state_dict(),
                dictionary=metadata,
            ),
            f,
        )
    here = Contrast.load().net
    old = Gesture.load(PARENT).net
    results = {}
    for name, m in (("before", old), ("now", here)):
        for col, tests in (("original", [(s, k, "") for s, k in held()]), ("contrast", list(items()))):
            result = score(m, tests)
            results[name + "_" + col] = result
            print(name, col, result["total"], flush=True)
    report = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        training=len(rows),
        counts={k: len(v) for k, v in groups.items()},
        params=sum(p.numel() for p in net.parameters()),
        voice=sum(p.numel() for p in say.parameters()),
        sha256=digest(ck),
        parent=cfg["sha256"],
        inputs=signature(rows),
        sources={
            **cfg["sources"],
            **{
                s: digest(ROOT / s)
                for s in (
                    "word_contrast.py",
                    "word_contrast_fit.py",
                    "word_contrast_course.py",
                    "word_contrast_cases.py",
                )
            },
        },
        development=results,
        scope="Normalized old and development phrases blocked. Repeated contexts for diagnostics, including out-of-role suppression. Positive scope labels ignore punctuation. Includes phrases from synthetic conversations used to choose this curriculum.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
