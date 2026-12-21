"""Train the N1 short-term social memory and separately evaluate held-out transitions."""

import argparse
import json
import time
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .affective_data import sample, situation, transition
from .affective_memory import ACTS, FEELINGS, GATES, LABELS, MODES, AffectiveMemory, N
from .concept_train import ROOT
from .continual import digest
from .timeline import batch_text, symbols


def make(r, n, ledger=None, wide=False):
    generator = sample
    if wide:
        from .affective_extend import wider

        generator = wider
    reports = []
    while len(reports) < n:
        text, *edits = generator(r)
        if not text or len(tuple(symbols(text))) > 94:
            continue
        if ledger is not None:
            ledger.add(sha256(text.encode("utf-8")).digest())
        prior, ages, day = situation(r)
        if wide:
            if r.random() < 0.23:
                prior = ("unknown", "unknown", "open")
            ages = tuple(1 if p in ("unknown", "open") else a for p, a in zip(prior, ages, strict=True))
        values, gates, action, support = transition(prior, ages, day, edits)
        reports.append(
            (
                text,
                edits,
                prior,
                (*[a / 6 for a in ages], day),
                values,
                gates,
                ACTS.index(action),
                support,
            )
        )
    text, edit, prior, ages, values, gate, act, support = zip(*reports, strict=True)

    def code(cols, vocab):
        return [torch.tensor([labels.index(x[i]) for x in cols]) for i, labels in enumerate(vocab)]

    categories = (FEELINGS, FEELINGS, MODES)
    p = torch.cat(
        [
            F.one_hot(v, len(labels))
            for v, labels in zip(code(prior, categories), categories, strict=True)
        ],
        1,
    ).float()
    return (
        batch_text(text)[0],
        code(edit, LABELS),
        p,
        torch.tensor(ages),
        code(values, categories),
        torch.stack(code(gate, [GATES] * 3), 1),
        torch.tensor(act),
        torch.tensor(support).float(),
    )


def loss(model, z, train):
    ids, targets, old, elapsed, new, addresses, labels, support = z
    events = model.encode(ids)
    loss_text = sum(F.cross_entropy(x, y) for x, y in zip(events, targets, strict=True))
    proposals = [x.softmax(-1) for x in events]
    if train:
        # Detach events in the control path for part of each batch. The
        # independently supervised readout avoids learning label side channels.
        teacher = torch.rand(len(ids), 1) < 0.58
        proposals = [
            torch.where(teacher, F.one_hot(y, v.shape[1]).float(), v)
            for v, y in zip(proposals, targets, strict=True)
        ]
    rows, gates, act, refs = model.transition(proposals, old, elapsed)
    slots = rows.split((N, N, len(MODES)), 1)
    reg = sum(F.nll_loss(row.clamp_min(1e-8).log(), val) for row, val in zip(slots, new, strict=True))
    where = F.cross_entropy(gates.transpose(1, 2), addresses)
    action = F.cross_entropy(act, labels)
    ref = F.binary_cross_entropy_with_logits(refs, support)
    accurate = [
        (x.argmax(-1) == y)
        for x, y in zip((*events, *slots, act), (*targets, *new, labels), strict=True)
    ]
    accurate.append(((refs > 0) == (support > 0)).all(1))
    match = torch.stack(accurate)
    return loss_text + where * 2 + action * 1.3 + ref * 1.4 + reg * 0.45, torch.cat(
        [match.float().mean(1), match.all(0).float().mean()[None]]
    ).detach()


def train(steps=7600, seed=358197, name="n1_affective", batch=40, resume=None):
    torch.set_num_threads(2)
    r = Random(seed)
    torch.manual_seed(seed)
    model = AffectiveMemory.warm() if not resume else AffectiveMemory.load(resume, voice=False).train()
    base = resume or "n1_polarity"
    if resume:
        model.empty_age = 1 / 6
    meta = dict(
        parent=digest(ROOT / "adapters" / (base + ".pt")),
        files={
            f: digest(ROOT / (f + ".py"))
            for f in ("affective_train", "affective_memory", "affective_data", "affective_extend")
        },
        seed=seed,
        steps=steps,
        batch=batch,
        log=[],
        parameters=sum(p.numel() for p in model.parameters()),
    )
    optim = torch.optim.AdamW(
        [
            dict(params=model.tok.parameters(), lr=0.0011),
            dict(
                params=[p for n, p in model.named_parameters() if not n.startswith("tok.")],
                lr=0.00165 if not resume else 0.00065,
            ),
        ],
        weight_decay=0.009,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=0.000095)
    t = time.monotonic()
    seen = set()
    window = []
    for i in range(1, steps + 1):
        error, acc = loss(model, make(r, batch, seen, wide=bool(resume)), True)
        optim.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.2, error_if_nonfinite=True)
        optim.step()
        schedule.step()
        window.append(acc)
        if i == 1 or i % 300 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(error.item(), 5),
                elapsed=round(time.monotonic() - t, 1),
                rates=[round(k, 4) for k in torch.stack(window).mean(0).tolist()],
            )
            print(row, flush=True)
            meta["log"].append(row)
            window = []
        if i in (3000, steps):
            path = ROOT / "adapters" / (name + ("_early" if i != steps else "") + ".pt")
            tmp = path.with_suffix(".part")
            torch.save(
                dict(
                    labels=(LABELS, FEELINGS, ACTS, GATES, MODES),
                    empty_age=model.empty_age,
                    model=model.state_dict(),
                ),
                tmp,
            )
            tmp.replace(path)
    model.eval()
    with torch.inference_mode():
        benchmark = torch.stack(
            [loss(model, make(r, 64, wide=bool(resume)), False)[1] for _ in range(100)]
        ).mean(0)
    ledger = ROOT / "adapters" / (name + ".examples")
    ledger.write_bytes(b"".join(sorted(seen)))
    meta.update(
        sha256=digest(path),
        unique=len(seen),
        ledger=digest(ledger),
        synthetic_validation=[round(k, 5) for k in benchmark.tolist()],
        fields=[
            "user_edit",
            "peer_edit",
            "request",
            "user",
            "peer",
            "mode",
            "action",
            "citation",
            "joint",
        ],
    )
    print(meta["synthetic_validation"], flush=True)
    (ROOT / "results" / ("affective_train_" + name + ".json")).write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=7600)
    p.add_argument("--name", default="n1_affective")
    p.add_argument("--seed", type=int, default=358197)
    p.add_argument("--resume")
    train(**vars(p.parse_args()))
