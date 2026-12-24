"""Expand one joint reader while preserving the former text-level exclusions."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .joint_turn import ACTS_ALL, NAME, PARENT, PHASES, SCHEMA, JointTurn, encode, room
from .joint_turn_data import examples
from .purpose_subject_fit import dataset


def data(seed):
    old = dataset(142083)
    held = {s for rows, test in old for s in test}
    add = examples(seed, held)
    overlap = {s for rows, test in old for s, p in rows}
    extra = set(Random(seed).sample(sorted({s for s, p in add} - overlap), 4260))
    return (*old, (add, extra))


def pack(pairs, schema=SCHEMA):
    xx = encode([s for (s, p), v in pairs])
    ph = F.one_hot(torch.tensor([PHASES.index(p) for (s, p), v in pairs]), len(PHASES)).float()
    y = torch.tensor(
        [[h.index(a) for h, a in zip(schema, (*v, room(v[0])), strict=True)] for k, v in pairs]
    )
    return xx, ph, y


@torch.no_grad()
def evaluate(net, val):
    x, u, y = val
    zz = []
    for a, b in zip(x.split(160), u.split(160), strict=True):
        xx = a[:, : int(a.ne(0).sum(1).max())]
        zz.append(torch.stack([p.argmax(-1) for p in net(xx, b)], dim=1))
    p = torch.cat(zz)
    passed = p.eq(y)
    ok = passed.all(1)
    assertive = torch.isin(
        p[:, 0], torch.tensor([ACTS_ALL.index(a) for a in ("state", "replace", "confirm")])
    )
    return dict(
        n=len(x),
        exact=int(ok.sum()),
        heads=passed.sum(0).tolist(),
        false_claim=int((assertive & ~ok).sum()),
        other_missed=int((y[:, 0].eq(0) & ~ok).sum()),
    )


def prepare(streams, schema=SCHEMA):
    sets = []
    counts = Counter()
    for rows, test in streams:

        def part(flag):
            return sorted(
                [(k, v) for k, v in rows.items() if (k[0] in test) == flag], key=lambda it: len(it[0][0])
            )

        train = part(False)
        counts.update(v[0] for k, v in train)
        sets.append((*pack(train, schema), pack(part(True), schema)))
    return sets, counts


def learn(
    net, sets, weights, seed, steps, lr, tag, counts, source, parent, logfreq=700, *, teacher=None
):
    dst = ROOT / "adapters" / (tag + ".pt")
    report = ROOT / "results" / ("train_" + tag + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    start = monotonic()
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00007)
    stats = []
    rng = Random(seed)
    print(counts, flush=True)
    for i in range(1, steps + 1):
        stream = rng.choices(sets, weights)[0]
        x, u, y, val = stream
        span = min(2000, len(x))
        lo = rng.randrange(len(x) - span + 1) if rng.random() > 0.04 else rng.choice((0, len(x) - span))
        ix = lo + torch.randint(span, (96,))
        z = x[ix]
        pred = net(z[:, : int(z.ne(0).sum(1).max())], u[ix])
        loss = sum(
            w * F.cross_entropy(b, c)
            for b, c, w in zip(pred, y[ix].T, (1.6, 1.0, 1.0, 0.53), strict=True)
        )
        if teacher is not None and stream is not sets[-1]:
            # Preserve all old classes in their original order. Unseen
            # classes on a replayed sample should receive zero target mass.
            with torch.no_grad():
                ref = teacher(z[:, : int(z.ne(0).sum(1).max())], u[ix])
            temperature = 2.6
            soft = 0
            for a, b, w in zip(pred, ref, (1.6, 1.0, 1.0, 0.53), strict=True):
                width = a.size(1) - b.size(1)
                if width < 0:
                    raise ValueError("former classes missing")
                targets = F.pad((b / temperature).softmax(-1), (0, width))
                soft = (
                    soft
                    + w
                    * F.kl_div((a / temperature).log_softmax(-1), targets, reduction="batchmean")
                    * temperature**2
                )
            loss = 0.14 * loss + 0.86 * soft
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % logfreq == 0 or i == steps:
            info = dict(
                step=i,
                seconds=round(monotonic() - start, 2),
                loss=round(float(loss.detach()), 6),
                scores=[evaluate(net.eval(), v) for x, u, y, v in sets],
            )
            stats.append(info)
            print(info, flush=True)
            net.train()
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=(net.schema, PHASES)), f)
    info = dict(
        seed=seed,
        steps=steps,
        lr=lr,
        streams=weights,
        training=[len(x) for x, u, y, v in sets],
        counts=counts,
        batch=96,
        params=sum(p.numel() for p in net.parameters()),
        stats=stats,
        sha256=digest(dst),
        source={f: digest(ROOT / f) for f in source},
        parent=digest(ROOT / "adapters" / (parent + ".pt")),
    )
    if teacher is not None:
        info.update(teacher=parent, temperature=temperature, replay_soft=0.86)
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(info, indent=2) + "\n")


def run(seed=637182):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    sets, counts = prepare(data(seed))
    learn(
        JointTurn.expand(),
        sets,
        [0.17, 0.14, 0.09, 0.60],
        seed,
        6300,
        0.00113,
        NAME,
        counts,
        [Path(__file__).name, "joint_turn.py", "joint_turn_data.py", "purpose_subject_fit.py"],
        PARENT,
    )


if __name__ == "__main__":
    run()
