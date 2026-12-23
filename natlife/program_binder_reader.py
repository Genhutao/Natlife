"""Learn reusable relation factors from training texts alone.

The labels are the public ordered curriculum's local factors.  No full program
or catalogue of admissible plans is provided to the reader at inference time.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .induction_eval import commit
from .order_concepts import AUX, ConceptReader, chunks, targets
from .order_course import corpus
from .order_reader import SLOTS
from .program_actions_run import hashed
from .program_binder import pad, sentence
from .program_binder_fit import RESULTS, ROOT, get_data, path, peak_mb, save_new, teaching

SEED = 188227
EPOCHS = 16
FIELDS = SLOTS + AUX


def reader_data(train, vocabulary):
    ordered, _ = corpus()
    factors = {q: targets(p) for q, p in ordered}

    @lru_cache(None)
    def arity(s):
        return len(ast.parse(s).body[0].args.args)

    attrs, inputs = [], []
    for q, s, family in train:
        if family == "ordered":
            record = factors[q]
            if record["arity"] != arity(s):
                raise ValueError("reader arity disagrees with the program")
        else:
            record = {"support": 0, "arity": arity(s)}
        attrs.append(record)
        inputs.append(torch.tensor([vocabulary.get(t, 1) for t in sentence(q)], dtype=torch.int32))
    labels = [sorted({a[k] for a in attrs if k in a}) for k in FIELDS]
    y = [[values.index(a[k]) if k in a else -100 for k, values in zip(FIELDS, labels, strict=True)] for a in attrs]
    return labels, inputs, torch.tensor(y)


def train_reader():
    target = path("reader", ".pt")
    log_file = path("reader_epochs", ".json")
    report_file = path("reader_training", ".json", RESULTS)
    if any(p.exists() for p in (target, report_file, log_file)):
        raise FileExistsError("reader already started")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    start = monotonic()
    data, stamp = get_data()
    train, info, _ = teaching()
    if info != data["manifest"]:
        raise ValueError("training drift")
    vocabulary = data["spec"]["vocab"]
    labels, x, y = reader_data(train, vocabulary)
    widths = list(map(len, labels))
    net = ConceptReader(len(vocabulary) + 2, labels)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.004, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0003)
    print("factor widths", widths, "examples", len(x), flush=True)
    history = []
    for epoch in range(1, EPOCHS + 1):
        total = count = hits = 0
        for ids in chunks(x, rng, 144):
            text = pad([x[i] for i in ids])
            rate = rng.choice((0, 0.01, 0.02, 0.035))
            if rate:
                text.masked_fill_((torch.rand(text.shape) < rate) & text.ne(0), 1)
            logits = net(text)
            truth = y[ids]
            loss = 0
            correct = torch.ones(len(ids), dtype=torch.bool)
            for i, z in enumerate(logits):
                target_i = truth[:, i]
                coefficient = 0.36 if i >= len(SLOTS) else 1
                loss += coefficient * F.cross_entropy(z, target_i, reduction="sum") / target_i.ne(-100).sum().clamp(min=1)
                correct &= target_i.eq(-100) | z.argmax(-1).eq(target_i)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(ids)
            count += len(ids)
            hits += int(correct.sum())
        schedule.step()
        history.append(dict(
            epoch=epoch, examples=count, exact=hits, loss=round(total / count, 6),
            elapsed=round(monotonic() - start, 2), peak_mb=peak_mb(),
        ))
        print(history[-1], flush=True)
        commit(log_file, history)
    report = dict(
        seed=SEED, epochs=EPOCHS, manifest=info, data_digest=stamp,
        source=digest(ROOT / "program_binder_reader.py"), labels=hashed(labels), supervision=hashed(y.tolist()),
        widths=widths, fields=list(FIELDS), parameters=sum(p.numel() for p in net.parameters()),
        steps=history, cpu_threads=1, torch=str(torch.__version__),
    )
    save_new(dict(reader=net.state_dict(), widths=widths, report=report), target)
    commit(report_file, dict(**report, sha256=digest(target)))
    print("trained reader", digest(target), flush=True)


if __name__ == "__main__":
    train_reader()

