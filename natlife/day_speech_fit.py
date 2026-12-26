"""Fit only the outer speech act. Rehearse the existing reader on unrelated inputs."""

import argparse
from collections import Counter
from hashlib import sha256
from random import Random

import torch
from torch.nn import functional as F

from .day_scope import draw
from .day_scope_eval import cases as retractions
from .day_speech import GATED, VERSION, Scoped
from .day_speech_course import fresh
from .native_pattern_archive import read
from .native_pattern_compete import contrasts
from .native_pattern_data import KINDS, excluded
from .native_pattern_learn import lesson, validate
from .native_pattern_runtime import components
from .native_phase import PhaseTrace
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    write_report,
)
from .pattern_blind import cases
from .role_description_eval import held

FILES = (
    "day_speech",
    "day_speech_course",
    "day_speech_fit",
    "day_scope_eval",
    "day_scope",
    "day_invariance",
    "day_rehearsal",
    "day_corrections",
    "day_lessons",
    "native_pattern_contrast",
    "native_pattern_rehearse",
    "native_pattern_archive",
    "native_pattern_data",
    "native_pattern_transfer",
    "native_pattern_narrative",
    "native_pattern_learn",
    "native_pattern_fit",
    "native_pattern_runtime",
    "native_pattern_compete",
    "native_trace",
    "native_trace_fit",
    "native_phase",
    "pattern_blind",
    "role_description_eval",
    "role_description_data",
    "role_entry_intent",
)


def reserve(buckets, ledger):
    protected = excluded()
    protected.update(fingerprint(s) for c in cases() for s in (*c["events"], c["question"]))
    protected.update(
        fingerprint(v) for _, _, _, q, arms in contrasts() for lines, _ in arms for v in (*lines, q)
    )
    if ledger & protected:
        raise ValueError("reserved material in parent")
    check = Random(81609)
    valid = []
    for (k, mode), stems in sorted(buckets["validation"].items()):
        for stem in stems:
            x = lesson(check, buckets["training"], k, mode, stem=stem)
            key = fingerprint(x.text)
            if key not in ledger and key not in protected and len(x.text) < CAP:
                protected.add(key)
                valid.append(x)
    extra = {fingerprint(text) for text in held()}
    extra.update(
        fingerprint(text)
        for _, lines, q, last, undo, quote, _, _ in retractions()
        for text in (*lines, q, last, undo, quote)
    )
    protected.update(extra - ledger)
    return valid, protected, extra


def objective(net, item, rows, old):
    with torch.no_grad():
        prior = net.reader(item).role
    delta = net.speech(item, net.reader.features)
    logits = net.combine(prior, delta)
    targets = torch.tensor([KINDS.index(x.intent) for x in rows])
    if net.version == GATED:
        # Rehearsed cases normally defer to the prior. Give explicit outer
        # supervision to retractions and to the paired mention controls.
        select = targets.clone()
        delegate = (select != KINDS.index("withdraw")) & (torch.arange(len(rows)) < old)
        delegate |= targets == KINDS.index("event")
        select[delegate] = len(KINDS)
        loss = F.cross_entropy(delta, select)
        loss += 0.22 * F.nll_loss(logits[~delegate], targets[~delegate])
        return loss, int(logits.argmax(-1).eq(targets).sum())
    loss = F.cross_entropy(logits, targets)
    # Retain the previous belief distribution where speech-act labels are unchanged.
    dist = F.kl_div(
        F.log_softmax(logits[:old] / 2, -1), F.softmax(prior[:old] / 2, -1), reduction="batchmean"
    )
    stability = delta[:old].square().mean()
    return loss + 0.5 * dist + 0.003 * stability, int(logits.argmax(-1).eq(targets).sum())


def train(tag, parent, archive, steps, seed, gated=False):
    if not tag.isalnum() or steps < 1:
        raise ValueError("bad arguments")
    target = STORE / f"pattern_{tag}.pt"
    report = REPORT / f"pattern_fit_{tag}.json"
    if target.exists() or report.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    buckets, meta = read(archive)
    tok, reader, _ = base(PhaseTrace)
    reader, _, ident, ledger = components(reader, parent, "d1")
    if isinstance(reader, Scoped):
        raise ValueError("expected an unbranched parent")
    inherited = len(ledger)
    valid, protected, extra = reserve(buckets, ledger)
    already = extra & ledger
    avoid = protected | already
    net = Scoped(reader, GATED if gated else VERSION)
    before = validate(tok, net, valid)
    print("before", before, flush=True)
    old = 32
    counts = Counter()
    opt = torch.optim.AdamW(net.speech.parameters(), lr=0.001, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00005)
    history = []
    total = hits = n = 0
    for step in range(1, steps + 1):
        rows, _ = draw(rng, buckets["training"], avoid, old)
        for _ in range(2):
            rows += fresh(rng, avoid)
        if any(fingerprint(x.text) in extra for x in rows):
            raise ValueError("reserved regression")
        counts.update(x.intent for x in rows)
        ledger.update(fingerprint(x.text) for x in rows)
        item = batch(tok, [x.text for x in rows])
        loss, ok = objective(net, item, rows, old)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.speech.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        total += float(loss.detach())
        hits += ok
        n += 1
        if step == 1 or step % 100 == 0 or step == steps:
            log = dict(step=step, loss=round(total / n, 6), accuracy=round(hits / (n * len(rows)), 6))
            history.append(log)
            print(log, flush=True)
            n = total = hits = 0
    after = validate(tok, net, valid)
    if ledger & protected:
        raise ValueError("overlap")
    saved = dict(
        tag=tag,
        source=parent,
        parent=ident["reader"],
        speech=net.version,
        archive=archive,
        archive_sha256=meta["sha256"],
        counts=dict(counts),
        seed=seed,
        steps=steps,
        width=old + 12,
        distinct=len(ledger),
        inherited=inherited,
        before=before,
        after=after,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        sources={f + ".py": digest(ROOT / (f + ".py")) for f in FILES},
        ledger=sha256("".join(sorted(ledger)).encode()).hexdigest(),
        log=history,
        scope="Only the outer speech-act branch changes. Frozen prior produces all dates, cue, field and content. History suites are regression tests.",
    )
    with target.open("xb") as stream:
        torch.save(dict(info=saved, state=net.state_dict(), ledger=sorted(ledger)), stream)
    write_report(report, dict(**saved, sha256=digest(target)))
    print("done", tag, after, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", required=True)
    cli.add_argument("--archive", default="narrative2400")
    cli.add_argument("--parent", default="days12")
    cli.add_argument("--seed", type=int, default=719851)
    cli.add_argument("--steps", type=int, default=1900)
    cli.add_argument("--gated", action="store_true")
    train(**vars(cli.parse_args()))
