"""Fit within-event attention without changing the persistent storage layout."""

from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .native_revision_fit import (
    CAP,
    REPORT,
    ROOT,
    STORE,
    PhaseTrace,
    Status,
    base,
    batch,
    contrasts,
    digest,
    exclusions,
    fingerprint,
    manifest,
    protected_texts,
    reserved,
    write_report,
)
from .native_span import DECISIONS, PARENT, AssertionScope
from .native_span import NAME as PREVIOUS
from .native_span_cases import trials
from .native_span_diagnostics import scenes
from .native_witness_cases import fresh
from .native_witness_course import course

NAME = "native_witness_v7"


def blocked():
    ban = {fingerprint(t) for t in protected_texts()}
    ban.update(exclusions(manifest("native_trace_probe_v5")))
    for gen in [contrasts, reserved]:
        ban.update(fingerprint(t) for _, a, b in gen() for t in (a, b))
    ban.update(fingerprint(t) for _, t, *_ in trials())
    ban.update(fingerprint(t) for _, t, *_ in fresh())
    ban.update(fingerprint(t) for *_, items in scenes() for row in items for t in row[:2])
    return ban


def train(seed=81519, steps=1050):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    pt = STORE / (NAME + ".pt")
    dest = REPORT / (NAME + ".json")
    if pt.exists() or dest.exists():
        raise FileExistsError(pt)
    info = manifest(PARENT)
    path = STORE / (PARENT + ".pt")
    if digest(path) != info["sha256"]:
        raise ValueError("wrong evidence model")
    for k, v in info["sources"].items():
        if digest(ROOT / k) != v:
            raise RuntimeError("source drift " + k)
    w = torch.load(path, weights_only=True, map_location="cpu")
    tok, net, _ = base(PhaseTrace)
    net.load_state_dict(w["net"])
    before = Status(net)
    before.load_state_dict(w["status"])
    m = AssertionScope(before)
    previous = manifest(PREVIOUS)
    old = STORE / (PREVIOUS + ".pt")
    if digest(old) != previous["sha256"] or any(
        digest(ROOT / p) != h for p, h in previous["sources"].items()
    ):
        raise RuntimeError("parent scope drift")
    old_state = torch.load(old, map_location="cpu", weights_only=True)
    if old_state["parent"] != info["sha256"] or old_state["labels"] != DECISIONS:
        raise RuntimeError("wrong parent")
    m.load_state_dict(old_state["scope"])
    parts = []
    base_params = []
    for n, p in m.named_parameters():
        (
            parts
            if n.split(".")[0] in ("global_read", "local_read", "pointer", "route", "position")
            else base_params
        ).append(p)
    opt = torch.optim.AdamW(
        [dict(params=base_params, lr=0.000145), dict(params=parts, lr=0.00068)],
        weight_decay=0.006,
        foreach=False,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00003)
    seen = set(old_state["inputs"])
    ban = blocked()
    init = monotonic()
    log = []
    count = Counter()
    for step in range(1, steps + 1):
        rows = [row for row in course(r) if 0 < len(row[0]) < CAP and fingerprint(row[0]) not in ban]
        texts, route, left, right = zip(*rows, strict=True)
        seen.update(map(fingerprint, texts))
        x = batch(tok, texts)
        y = torch.tensor(route)
        a, b = torch.tensor(left), torch.tensor(right)
        z, l, u, v = m(x)
        take = y.eq(1)
        pos = torch.arange(v.shape[1])[None, :]
        include = (pos >= a[:, None]) & (pos <= b[:, None]) & take[:, None]
        keep = x.context.ne(0)
        mask = F.binary_cross_entropy_with_logits(v[keep], include[keep].float())
        loss = (
            F.cross_entropy(z, y)
            + 0.54 * (F.cross_entropy(l[take], a[take]) + F.cross_entropy(u[take], b[take]))
            + 0.75 * mask
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        count.update(
            n=len(rows),
            selected=int(take.sum()),
            correct=int(z.argmax(1).eq(y).sum()),
            span=int((take & l.argmax(1).eq(a) & u.argmax(1).eq(b)).sum()),
        )
        if step == 1 or step % 450 == 0 or step == steps:
            ev = dict(step=step, seconds=round(monotonic() - init, 1), **count)
            print(ev, flush=True)
            log.append(ev)
    if seen & ban:
        raise ValueError("leaked text")
    sources = {
        **previous["sources"],
        **{
            k: digest(ROOT / k)
            for k in [
                Path(__file__).name,
                "native_witness_course.py",
                "native_witness_cases.py",
                "native_span_diagnostics.py",
                "native_span.py",
                "native_span_cases.py",
            ]
        },
    }
    meta = dict(
        seed=seed, steps=steps, parent=info["sha256"], continued=previous["sha256"], sources=sources
    )
    with pt.open("xb") as f:
        torch.save(dict(**meta, scope=m.eval().state_dict(), inputs=sorted(seen), labels=DECISIONS), f)
    write_report(
        dest,
        dict(
            **meta,
            params=sum(p.numel() for p in m.parameters()),
            sha256=digest(pt),
            distinct=len(seen),
            blocked=len(ban),
            history=log,
            scope="Continue the v6 slow observation reader. Input fingerprints and distinct count are cumulative. The fact encoder, address similarity, generative model and evidence checks remain unchanged. All counts here are training observations.",
        ),
    )


if __name__ == "__main__":
    train()
