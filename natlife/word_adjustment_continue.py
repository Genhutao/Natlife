"""Add matched alternatives and question-only controls to the first shared encoder."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .word_adjustment_extra import supplement
from .word_adjustment_fit import (
    FORMS,
    LIMIT,
    MODEL,
    NAME,
    REPORT,
    ROOT,
    SCHEMA,
    Adjust,
    assess,
    cases,
    digest,
    exchange_held,
    held,
    items,
    lesson,
    normalize,
    pack,
    signature,
    write_report,
)

TUNED = ROOT / "adapters" / (NAME + "_context.pt")
AUDIT = ROOT / "results" / ("train_" + NAME + "_context.json")


def refine(seed=110029, n=1850, steps=1470):
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    if TUNED.exists() or AUDIT.exists():
        raise FileExistsError(TUNED)
    prior = json.loads(REPORT.read_text("utf8"))
    if digest(MODEL) != prior["sha256"] or any(
        digest(ROOT / k) != v for k, v in prior["sources"].items()
    ):
        raise ValueError("previous read drift")
    rows, val, _ = lesson(prior["seed"], prior["draws"])
    if signature(rows) != prior["inputs"]:
        raise ValueError("replay mismatch")
    test = list(cases())
    controls = [(s, "other", "other", "direct") for fn in (held, exchange_held, items) for s, *_ in fn()]
    skip = {normalize(t) for t, *_ in val + test + controls + rows}
    pool = {}
    r = Random(seed)
    for _ in range(n):
        for row in supplement(r):
            s, k, *_ = row
            h = normalize(s)
            if not h or h in skip or len(s) > LIMIT:
                continue
            pool[h, k] = row
    added = list(pool.values())
    m = Adjust()
    m.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True)["reader"])
    x, o, c, y = pack(rows + added)
    by = [(y[: len(rows), 0] == i).nonzero().flatten() for i in range(len(FORMS))]
    extra = [(y[len(rows) :, 0] == i).nonzero().flatten() + len(rows) for i in range(len(FORMS))]
    blocks = [(j, 32 if i == 0 else 3) for i, j in enumerate(by)] + [
        (j, 11 if i == 0 else 2) for i, j in enumerate(extra) if len(j)
    ]
    print(len(rows), len(added), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.00055, weight_decay=0.008)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    m.train()
    history = []
    for step in range(1, steps + 1):
        b = torch.cat([j[torch.randint(len(j), (size,))] for j, size in blocks])
        w = int(x[b].ne(0).sum(1).max())
        out = m(x[b, :w], o[b, :w], c[b])
        loss = sum(
            F.cross_entropy(z, s) * p
            for z, s, p in zip(out, y[b].T, (1.0, 0.3, 0.3, 0.28, 0.2, 0.35, 0.26), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        anneal.step()
        if step == 1 or step % 450 == 0 or step == steps:
            history.append(
                dict(
                    step=step, loss=round(float(loss.detach()), 6), seconds=round(monotonic() - start, 1)
                )
            )
            print(history[-1], flush=True)
    with TUNED.open("xb") as f:
        torch.save(dict(schema=SCHEMA, forms=FORMS, reader=m.eval().state_dict()), f)
    results = dict(
        synthetic=assess(m, val, 8), transfer=assess(m, test, 200), unrelated=assess(m, controls)
    )
    for k, v in results.items():
        print(k, v["passed"], v["count"], flush=True)
    write_report(
        AUDIT,
        dict(
            seed=seed,
            steps=steps,
            draws=n,
            history=history,
            sha256=digest(TUNED),
            parent=prior["sha256"],
            params=prior["params"],
            inputs=signature(added),
            training=len(rows) + len(added),
            supplement=len(added),
            counts=Counter(k for _, _, k, _ in added),
            results=results,
            sources={
                **prior["sources"],
                **{f: digest(ROOT / f) for f in [Path(__file__).name, "word_adjustment_extra.py"]},
            },
            scope="Development set reused after error analysis. Supplement excludes normalized previous training and development utterances.",
        ),
    )


if __name__ == "__main__":
    refine()
