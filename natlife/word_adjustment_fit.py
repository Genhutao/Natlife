"""Fit observed value, speaker, request direction and dependence on the last concept."""

from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .native_trace_fit import write_report
from .word_adjustment import (
    FORMS,
    LIMIT,
    NAME,
    PARENT,
    SCHEMA,
    Adjust,
    choose,
    inputs,
    stimulus,
)
from .word_adjustment_cases import cases
from .word_adjustment_course import mixed
from .word_contrast_cases import items
from .word_gesture_fit import (
    ROOT,
    config,
    digest,
    exchange_held,
    held,
    normalize,
    signature,
)

MODEL = ROOT / "adapters" / (NAME + "_read.pt")
REPORT = ROOT / "results" / ("train_" + NAME + "_read.json")


def labels(k, link):
    return (k, link, *FORMS[k])


def lesson(seed, n):
    r = Random(seed)
    heldout = {normalize(s) for fn in (held, exchange_held, items, cases) for s, *_ in fn()}
    ambiguous = set()
    table = {}
    for i in range(n):
        for s, prev, y, link in mixed(r, i):
            h = normalize(s)
            j = (h, prev)
            if not h or len(s) > LIMIT or h in heldout or j in ambiguous:
                continue
            if j in table and table[j][2:] != (y, link):
                ambiguous.add(j)
                del table[j]
            else:
                table[j] = (s, prev, y, link)
    hold = set(r.sample(sorted({k for k, _ in table}), 2600))
    rows = []
    val = []
    for (h, _), v in table.items():
        (val if h in hold else rows).append(v)
    return rows, val, len(ambiguous)


def pack(rows):
    t, c, f, l = zip(*rows, strict=True)
    x, o = inputs(t)
    v = torch.tensor(
        [
            [v.index(i) for v, i in zip(SCHEMA, labels(k, a), strict=True)]
            for k, a in zip(f, l, strict=True)
        ]
    )
    return x, o, stimulus(c), v


@torch.no_grad()
def assess(m, rows, save=40):
    m.eval()
    x, o, c, y = pack(rows)
    results = [[] for _ in SCHEMA]
    for j in range(0, len(x), 144):
        part = slice(j, j + 144)
        for vs, t in zip(results, m(x[part], o[part], c[part]), strict=True):
            vs.append(t)
    z = [torch.cat(v) for v in results]
    errors = []
    groups = {}
    for i, (s, k, label, link) in enumerate(rows):
        pred = choose(z, i, k)
        value = (pred.frame, "prior" if pred.prior else "direct") if pred else ("other", "direct")
        score = value == (label, link)
        groups.setdefault(label, Counter()).update(count=1, passed=int(score))
        if not score:
            errors.append(
                [
                    s,
                    k,
                    label,
                    *value,
                    SCHEMA[0][int(z[0][i].argmax())],
                    round(float(z[0][i].softmax(-1).max()), 3),
                ]
            )
    return dict(
        count=len(rows),
        passed=len(rows) - len(errors),
        by=groups,
        errors=errors[:save],
        raw=[int(t.argmax(-1).eq(col).sum()) for t, col in zip(z, y.T, strict=True)],
    )


def run(seed=149271, n=2000, steps=2510):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    if MODEL.exists() or REPORT.exists():
        raise FileExistsError(NAME)
    cfg = config(PARENT)
    start = monotonic()
    rows, val, dropped = lesson(seed, n)
    fresh = list(cases())
    test = {normalize(t) for t, *_ in fresh + val}
    if test.intersection(normalize(t) for t, *_ in rows):
        raise ValueError("overlap")
    print("dataset", len(rows), len(val), dropped, flush=True)
    x, o, c, y = pack(rows)
    net = Adjust.warm()
    extra = [p for k, p in net.named_parameters() if k.split(".")[0] not in ("answers", "emb")]
    opt = torch.optim.AdamW(
        [
            dict(params=extra, lr=0.00095),
            dict(params=net.emb.parameters(), lr=0.0028),
            dict(params=net.answers.parameters(), lr=0.002),
        ],
        weight_decay=0.006,
    )
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000048)
    count = Counter()
    progress = []
    ids = [(y[:, 0] == k).nonzero().flatten() for k in range(len(FORMS))]
    if any(len(j) == 0 for j in ids):
        raise ValueError("missing label")
    for step in range(1, steps + 1):
        b = torch.cat([j[torch.randint(len(j), (45 if i == 0 else 4,))] for i, j in enumerate(ids)])
        width = int(x[b].ne(0).sum(1).max())
        net.train()
        out = net(x[b, :width], o[b, :width], c[b])
        loss = 0
        for z, t, w in zip(out, y[b].T, (1.0, 0.4, 0.34, 0.30, 0.24, 0.36, 0.30), strict=True):
            alt = z.masked_fill(F.one_hot(t, z.shape[1]).bool(), -1e4).amax(1)
            own = z.gather(1, t[:, None]).squeeze(1)
            loss = loss + w * (F.cross_entropy(z, t) + 0.045 * (4.0 + alt - own).relu().mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        count.update(n=len(b), right=int(out[0].argmax(1).eq(y[b, 0]).sum()))
        if step == 1 or step % 500 == 0 or step == steps:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 5),
                elapsed=round(monotonic() - start, 2),
                **count,
            )
            progress.append(row)
            print(row, flush=True)
    net.eval()
    with MODEL.open("xb") as f:
        torch.save(dict(schema=SCHEMA, forms=FORMS, reader=net.state_dict()), f)
    results = {
        "synthetic": assess(net, val, 8),
        "transfer": assess(net, fresh, 200),
        "unrelated": assess(
            net,
            [(s, "other", "other", "direct") for fn in (held, exchange_held, items) for s, *_ in fn()],
        ),
    }
    for k, v in results.items():
        print(k, v["passed"], v["count"], flush=True)
    extra = [
        "word_adjustment.py",
        "word_adjustment_course.py",
        "word_adjustment_cases.py",
        "word_gesture_fit.py",
        "word_contrast_cases.py",
        "word_exchange_course.py",
        "word_focus_course.py",
        "word_gesture_course.py",
        Path(__file__).name,
    ]
    write_report(
        REPORT,
        dict(
            seed=seed,
            steps=steps,
            draws=n,
            ambiguous=dropped,
            sources={**cfg["sources"], **{f: digest(ROOT / f) for f in extra}},
            parent=cfg["sha256"],
            params=sum(p.numel() for p in net.parameters()),
            sha256=digest(MODEL),
            training=len(rows),
            text_count=len({normalize(t) for t, *_ in rows}),
            inputs=signature(rows),
            training_counts=Counter(k for _, _, k, _ in rows),
            history=progress,
            results=results,
            scope="One-turn scalar feedback and reference. Current text plus one previous concept, no historical text. Generated families share patterns. Previously seen failures are regression.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    run()
