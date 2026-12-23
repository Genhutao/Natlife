"""Refit the published lexical recurrent model using the binder pilot split."""

from __future__ import annotations

from random import Random
from time import monotonic

import torch

from .continual import digest
from .induction_eval import commit
from .program_binder_fit import RESULTS, ROOT, path, peak_mb, save_new, teaching
from .program_recall import Policy
from .program_recall_fit import SEED, build, data

TAG = "recall"
EPOCHS = 50


def fit():
    model_file = path(TAG, ".pt")
    report = path(TAG + "_training", ".json", RESULTS)
    epochs = path(TAG + "_epochs", ".json")
    if any(p.exists() for p in (model_file, report, epochs)):
        raise FileExistsError("baseline already started")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    t0 = monotonic()
    records, manifest, _ = teaching()
    train = [(q, s) for q, s, _ in records]
    vocab, table, rows = data(train)
    net = Policy(len(vocab) + 1, len(table))
    n = sum(x.numel() for x in net.parameters())
    print("baseline", len(rows), len(vocab), len(table), n, round(monotonic() - t0, 1), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.006, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00023)
    history = []
    for epoch in range(1, EPOCHS + 1):
        hit = total = steps = 0
        average = 0
        for batch in build(rows, rng, epoch):
            opt.zero_grad(set_to_none=True)
            loss, k, m = net.loss(*batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            hit += k
            total += m
            average += float(loss.detach())
            steps += 1
        schedule.step()
        history.append(dict(
            epoch=epoch, correct=hit, positions=total, loss=round(average / steps, 6),
            elapsed=round(monotonic() - t0, 2), peak_mb=peak_mb(),
        ))
        print(history[-1], flush=True)
        commit(epochs, history)
    summary = dict(
        tag=TAG, scope="Recurrent lexical control, same split before representation-specific rejection.",
        manifest=manifest, seed=SEED, epochs=EPOCHS, cpu_threads=1, torch=str(torch.__version__),
        parameters=n, steps=history, peak_mb=peak_mb(),
        extra_sources={name: digest(ROOT / name) for name in (
            "program_recall.py", "program_recall_fit.py", "program_binder_baseline.py", "order_tokens.py"
        )},
        training=dict(inputs=len(train), programs=len(rows), words=len(vocab), pieces=len(table) - 3),
    )
    save_new(dict(terms=vocab, units=table, weights=net.state_dict(), report=summary), model_file)
    commit(report, dict(**summary, sha256=digest(model_file)))
    print("trained", report.name, digest(model_file), flush=True)


if __name__ == "__main__":
    fit()

