"""Fit simultaneous attribution and read eligibility on a frozen scene embedding."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .word_inquiry import (
    ACCESS,
    FIELDS,
    FORMAT,
    LIMIT,
    NAME,
    PARENT,
    RESULT,
    VOICE,
    Question,
    Speller,
    decision,
    inputs,
    shared,
    vector,
)
from .word_inquiry_course import lines, probe, samples, target
from .word_sharing import Sharing
from .word_sharing_fit import (
    ROOT,
    checks,
    config,
    controls,
    digest,
    normalize,
    signature,
    write_report,
)

MODEL = ROOT / "adapters" / (NAME + ".pt")
REPORT = ROOT / "results" / ("train_" + NAME + ".json")
CONDITIONS = list(product(*ACCESS))


def train_voice():
    rows = list(lines())
    x, y = zip(*rows, strict=True)
    vocab = ("", *sorted(set("".join(y))))
    width = max(map(len, y)) + 1
    features = vector(x, VOICE)
    targets = torch.tensor([[vocab.index(k) for k in s] + [0] * (width - len(s)) for s in y])
    m = Speller(VOICE, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=0.002)
    for j in range(1, 1251):
        z = m(features)
        loss = F.cross_entropy(z.transpose(1, 2), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 25 == 0 and z.argmax(-1).eq(targets).all() and float(loss.detach()) < 0.001:
            break
    assert all(m.spell(f) == s for f, s in rows)
    return (
        m,
        (width, vocab),
        dict(
            count=len(rows),
            steps=j,
            inputs=signature(rows),
            parameters=sum(p.numel() for p in m.parameters()),
        ),
    )


def data(seed, draws):
    r = Random(seed)
    transfer = list(probe())
    excluded = {normalize(t) for t, *_ in transfer}
    prior = {normalize(t): t for t, *_ in [*checks(), *controls()] if normalize(t) not in excluded}
    excluded.update(prior)
    table = {}
    rejected = set()
    for j in range(draws):
        for t, k, item in samples(r, j):
            if len(t) > LIMIT:
                continue
            u = normalize(t)
            if not u or u in excluded or u in rejected:
                continue
            if u in table and table[u][1:] != (k, item):
                table.pop(u)
                rejected.add(u)
            else:
                table[u] = (t, k, item)
    hold = set(r.sample(sorted(table), 3200))
    train = [v for key, v in table.items() if key not in hold]
    val = [v for key, v in table.items() if key in hold]
    return (
        train,
        dict(generated=val, transfer=transfer, controls=[(t, "other", "") for t in prior.values()]),
        len(rejected),
    )


def pack(rows):
    ids, order = inputs([t for t, k, v in rows])
    classes = sorted(set(k for _, k, _ in rows))
    table = torch.tensor(
        [
            [
                [c.index(h) for c, h in zip((*FIELDS, RESULT), target(k, access), strict=True)]
                for access in CONDITIONS
            ]
            for k in classes
        ]
    )
    first = [t.index(v) if v else -100 for t, k, v in rows]
    last = [i + len(v) - 1 if v else -100 for i, (_, k, v) in zip(first, rows, strict=True)]
    return (
        ids,
        order,
        table,
        torch.tensor([classes.index(k) for t, k, v in rows]),
        torch.tensor([first, last]).T,
    )


@torch.inference_mode()
def evaluate(base, net, rows):
    net.eval()
    expanded = [(*row, c) for row in rows for c in CONDITIONS]
    groups = defaultdict(Counter)
    errors = []
    for j in range(0, len(expanded), 220):
        chunk = expanded[j : j + 220]
        z = net(*shared(base, *inputs([x[0] for x in chunk])), vector([x[3] for x in chunk], ACCESS))
        for i, (t, k, item, c) in enumerate(chunk):
            gold = target(k, c)
            y = decision(z, i)
            span = t[y.start : y.end] if y else ""
            ok = (not y and gold[-1] == "pass") or (
                bool(y)
                and (y.topic, y.actor, y.relation, y.reference, y.effect) == gold
                and span == item
            )
            groups[k].update(count=1, passed=int(ok))
            if not ok:
                errors.append([t, k, c, item, y.effect if y else "pass", span])
    return dict(
        count=len(expanded), passed=len(expanded) - len(errors), groups=groups, errors=errors[:68]
    )


def run(seed=424713, draws=1900, steps=2500):
    if MODEL.exists() or REPORT.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    cfg = config(PARENT)
    base = Sharing.load(PARENT).reader.requires_grad_(False).eval()
    train, tests, n = data(seed, draws)
    print(len(train), n, Counter(t[1] for t in train), flush=True)
    ids, order, table, y, span = pack(train)
    state = vector(CONDITIONS, ACCESS)
    pools = defaultdict(list)
    for j, (_, k, _) in enumerate(train):
        pools[k].append(j)
    groups = [
        (torch.tensor(v), 64 if k == "other" else 16 if k == "report" else 13) for k, v in pools.items()
    ]
    net = Question()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00188, weight_decay=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000041)
    trace = []
    for step in range(1, steps + 1):
        b = torch.cat([v[torch.randint(len(v), (count,))] for v, count in groups])
        w = int(ids[b].ne(0).sum(1).max())
        access = torch.randint(len(CONDITIONS), (len(b),))
        z = net(*shared(base, ids[b, :w], order[b, :w]), state[access])
        labels = torch.cat((table[y[b], access], span[b]), 1)
        loss = sum(
            a * F.cross_entropy(q, t)
            for q, t, a in zip(z, labels.T, (1.0, 0.78, 0.65, 0.33, 0.76, 0.47, 0.47), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, steps) or step % 400 == 0:
            trace.append([step, round(float(loss.detach()), 6)])
            print(trace[-1], flush=True)
    voice, dic, metrics = train_voice()
    results = {k: evaluate(base, net, v) for k, v in tests.items()}
    print([(k, q["passed"], q["count"]) for k, q in results.items()], flush=True)
    with MODEL.open("xb") as stream:
        torch.save(
            dict(
                format=FORMAT,
                reader=net.state_dict(),
                voice=voice.state_dict(),
                dictionary=dic,
                parent=cfg["sha256"],
            ),
            stream,
        )
    names = (
        "word_inquiry.py",
        "word_inquiry_course.py",
        "word_sharing_fit.py",
        "reception_appraisal_course.py",
        Path(__file__).name,
    )
    sources = {**cfg["sources"], **{k: digest(ROOT / k) for k in names}}
    write_report(
        REPORT,
        dict(
            seed=seed,
            steps=steps,
            draws=draws,
            parent=cfg["sha256"],
            sources=sources,
            training=len(train),
            inputs=signature(train),
            params=sum(p.numel() for p in net.parameters()),
            sha256=digest(MODEL),
            voice=metrics,
            history=trace,
            results=results,
            ambiguous=n,
            scope="Synthetic families, four pointer conditions per text. Transfer contains previously observed problems. Controls check only abstention. Speech quotes use exact volatile one-turn L1, never a persistent fact.",
        ),
    )


if __name__ == "__main__":
    run()
