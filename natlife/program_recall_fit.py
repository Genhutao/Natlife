"""Fit one recurrent policy on diverse historical teaching data and ordered tasks."""

import json
from collections import Counter, defaultdict
from random import Random
from time import monotonic

import torch

from .continual import digest
from .induction_audit import family
from .order_course import corpus
from .order_fit import ROOT, STORE
from .order_program import lower
from .program_actions_run import hashed, snapshot
from .program_provenance import structural
from .program_recall import (
    BEGIN,
    END,
    MAX_LEN,
    SYNTACTIC,
    Policy,
    Writer,
    bag,
    dependencies,
    indices,
    lexicon,
    role,
    units,
    unpack,
)

WEIGHTS = STORE / "program_recall.pt"
REPORT = ROOT / "results/program_recall_training.json"
SEED = 708517
FILES = (
    "program_recall.py",
    "program_recall_fit.py",
    "order_course.py",
    "order_program.py",
    "order_reader.py",
    "order_tokens.py",
    "typed_actions_model.py",
)


def course():
    full, earlier, verified = snapshot()
    training, dev = corpus()
    templates = {p: lower(p) for _, p in training + dev}
    train = [(q, s) for q, s, _ in earlier]
    train.extend((q, templates[p]) for q, p in training)
    sources = {s for _, s in train}
    families = {family(s) for s in sorted(sources)}
    withheld = {}
    for q, p in dev:
        if p not in withheld and family(templates[p]) not in families:
            withheld[p] = (q, templates[p])
    metadata = dict(
        upstream=verified,
        train=hashed(train),
        inputs=len(train),
        programs=len(sources),
        validation=hashed(list(withheld.values())),
        unseen=len(withheld),
        files={k: digest(ROOT / k) for k in FILES},
    )
    return train, list(withheld.values()), metadata, full, training


def data(train):
    texts = defaultdict(list)
    vocab = lexicon(q for q, _ in train)
    for q, s in train:
        texts[s].append(indices(q, vocab))
    seqs = {s: units(s) for s in texts}
    counts = Counter()
    for s, seq in seqs.items():
        if structural(s) != structural(unpack(seq)):
            raise ValueError("lossy representation")
        if len(seq) >= MAX_LEN:
            raise ValueError("out of range")
        counts.update(seq)
    table = [(), (), ()] + [piece for piece, _ in counts.most_common()]
    idx = {t: i for i, t in enumerate(table)}
    rows = []
    for s, seq in seqs.items():
        y = torch.tensor([BEGIN] + [idx[t] for t in seq] + [END])
        ctrl = torch.tensor([role(t) for t in seq] + [5 + len(SYNTACTIC)])
        reads = torch.tensor(dependencies(seq) + [0])
        rows.append((texts[s], y, ctrl, reads))
    return vocab, table, rows


def build(rows, rng, epoch):
    from torch.nn.utils.rnn import pad_sequence

    # Each epoch changes the wording and removes earlier fragments.
    batch = sorted(
        [(rng.choice(texts), out, ctl, reads) for texts, out, ctl, reads in rows],
        key=lambda x: len(x[1]) + rng.randint(0, 17),
    )
    examples = []
    for i in range(0, len(batch), 48):
        cues, t, ctrl, reads = zip(*batch[i : i + 48], strict=True)
        enc = bag(cues)
        enc[0].masked_fill_(torch.rand(enc[0].shape) < (0.1 if epoch < 35 else 0.04), 0)
        ids = pad_sequence(t, batch_first=True)
        x = ids[:, :-1].clone()
        x.masked_fill_((torch.rand(x.shape) < (0.06 if epoch < 35 else 0.01)) & (x > END), 0)
        examples.append(
            (
                enc,
                x,
                ids[:, 1:],
                pad_sequence(ctrl, batch_first=True),
                pad_sequence(reads, batch_first=True),
            )
        )
    rng.shuffle(examples)
    return examples


def evaluate(package, cases):
    writer = Writer(package)
    todo = [indices(q, writer.vocab) for q, s in cases]
    allrows = []
    for j in range(0, len(todo), 32):
        allrows.extend(writer.decode(todo[j : j + 32]))
    ok = Counter()
    for item, (q, s) in zip(allrows, cases, strict=True):
        code = structural(item["answer"])
        ok.update(
            n=1,
            finished=int(item["diag"]["ended"]),
            exact=int(code == structural(s)),
            valid=int(bool(item["answer"] and code)),
        )
    return dict(ok)


def fit(epochs=50):
    if WEIGHTS.exists() or REPORT.exists():
        raise FileExistsError("existing model")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    t0 = monotonic()
    train, dev, meta, _, _ = course()
    print("courses", len(train), len(dev), flush=True)
    vocab, table, rows = data(train)
    net = Policy(len(vocab) + 1, len(table))
    n = sum(x.numel() for x in net.parameters())
    print("initialized", len(rows), len(vocab), len(table), n, round(monotonic() - t0, 1), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.006, foreach=False)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00023)
    log = []
    for epoch in range(1, epochs + 1):
        correct = total = 0
        for batch in build(rows, rng, epoch):
            opt.zero_grad(set_to_none=True)
            loss, k, m = net.loss(*batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            correct += k
            total += m
        sch.step()
        log.append(
            dict(
                epoch=epoch,
                correct=correct,
                total=total,
                loss=round(float(loss.detach()), 6),
                seconds=round(monotonic() - t0, 2),
            )
        )
        print(log[-1], flush=True)
    package = dict(terms=vocab, units=table, weights=net.state_dict())
    trained = list(dict.fromkeys(s for _, s in train))
    subset = set(trained[::24])
    seen = [(q, s) for q, s in train if s in subset][:160]
    report = dict(
        seed=SEED,
        meta=meta,
        steps=log,
        parameters=n,
        pieces=len(table) - 3,
        words=len(vocab),
        known=evaluate(package, seen),
        held=evaluate(package, dev),
    )
    with WEIGHTS.open("xb") as h:
        torch.save(dict(report=report, **package), h)
    with REPORT.open("x", encoding="utf8") as h:
        json.dump(dict(report, sha256=digest(WEIGHTS)), h, ensure_ascii=False, indent=2)
        h.write("\n")
    print("final", report["known"], report["held"], flush=True)


if __name__ == "__main__":
    fit()
