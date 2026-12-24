"""Joint evidence and pointer adaptation. No text from a probe is replayed."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import psutil
import torch

from .native_alignment_fit import exclusions, margin
from .native_alignment_probe import inputs as legacy
from .native_balance_cases import inputs as temporal
from .native_confirm_cases import inputs as revised
from .native_confirm_fit import matched
from .native_evidence import Status
from .native_evidence_cases import inputs as challenged
from .native_evidence_fit import supervise
from .native_metric_cases import inputs as near
from .native_phase import PhaseTrace
from .native_telling_cases import inputs as protected
from .native_telling_data import course
from .native_trace import CAP, batch
from .native_trace_fit import (
    REPORT,
    ROOT,
    STORE,
    base,
    digest,
    fingerprint,
    labels,
    semantic_loss,
    write_report,
)
from .native_visit_cases import inputs as visits

NAME = "native_telling_v1"
PARENTS = (
    ("native_trace_fit_v10", "native_trace_v10"),
    ("train_confirmation9", "confirmation9"),
)
SOURCES = (
    "native_telling_data.py",
    "native_telling_cases.py",
    "native_alignment_fit.py",
    "native_alignment_probe.py",
    "native_balance_cases.py",
    "native_confirm_cases.py",
    "native_confirm_fit.py",
    "native_evidence_cases.py",
    "native_evidence_fit.py",
    "native_metric_cases.py",
    "native_phase.py",
    "native_trace_fit.py",
    "native_trace.py",
    "native_visit_fit.py",
    "native_visit_cases.py",
    "native_evidence.py",
    "native_phase_data.py",
)


def manifest(k):
    return json.loads((REPORT / (k + ".json")).read_text("utf8"))


def train(tag=NAME, seed=417016, steps=1550):
    if not tag.replace("_", "").isalnum() or steps < 1:
        raise ValueError(tag)
    pt = STORE / (tag + ".pt")
    report = REPORT / (tag + ".json")
    if pt.exists() or report.exists():
        raise FileExistsError(pt)
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    tok, net, _ = base(PhaseTrace)
    status = Status(net)
    blocked = {
        fingerprint(t)
        for gen in (legacy, temporal, revised, challenged, near, protected, visits)
        for t in gen()
    }
    holdout = {fingerprint(t) for t in protected()}
    blocked.update(exclusions(manifest("native_trace_probe_v5")))
    parents = {}
    overlap = {}
    for src, name in PARENTS:
        cfg = manifest(src)
        path = STORE / (name + ".pt")
        h = digest(path)
        if h != cfg["sha256"]:
            raise ValueError(name)
        sources = cfg.get("sources") or cfg["info"]["training_inputs"]
        for k, v in sources.items():
            if digest(ROOT / k) != v:
                raise ValueError(k)
        parents[name] = h
        state = torch.load(path, map_location="cpu", weights_only=True)
        if name == "confirmation9":
            status.load_state_dict(state["status"])
            overlap[name] = len(holdout.intersection(state["inputs"]))
        else:
            net.load_state_dict(state["state"])
            overlap[name] = sum(
                len(holdout.intersection(xs)) for xs in state["ledger"].values()
            )
        del state
    if any(overlap.values()):
        raise ValueError(overlap)
    # Preserve the phase transform so old addresses can still compete exactly.
    for key in ("relations", "empty", "frame_gain", "cue_gain", "shift", "sensitivity"):
        getattr(net, key).requires_grad_(False)
    params = [p for m in (net, status) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": net.parameters(), "lr": 0.00021},
            {"params": status.parameters(), "lr": 0.00014},
        ],
        weight_decay=0.008,
        foreach=False,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000025)
    hist = []
    seen = set()
    counts = Counter()

    def approved(text):
        fp = fingerprint(text)
        if len(text) >= CAP or fp in blocked:
            counts.update(excluded=1)
            return False
        seen.add(fp)
        return True

    for step in range(1, steps + 1):
        pairs = [(a, b) for a, b in course(r) if approved(a[0]) and approved(b[0])]
        rows = [q for pair in pairs for q in pair]
        prompt = [row[0] for row in rows]
        gold = torch.tensor([labels(x) for x in rows])
        extra = [(s, a, b) for s, a, b in matched(r) if approved(s)]
        pack = batch(tok, prompt + [s for s, _, _ in extra])
        out = net(pack.select(torch.arange(len(rows))))
        targets = gold[:, 3:]
        # A single incorrect span boundary can rebind the entire episode.
        hard = margin(out.spans.flatten(1, 3), targets) * targets.ne(0)
        cue_pairs = [
            2 * i
            for i, ((_, a), (_, b)) in enumerate(pairs)
            if a and b and a[0][:3] == b[0][:3]
        ]
        joint = out.cue[cue_pairs, 0]
        other = out.cue[[i + 1 for i in cue_pairs], 0]
        sim = (joint * other).sum(-1)
        loc = (
            semantic_loss(out, gold)
            + 0.23 * hard.amax(1).mean()
            + 0.14 * margin(out.role, gold[:, 0]).mean()
            + 0.35 * (0.99 - sim).relu().mean()
        )
        claims = torch.cat([gold[:, :2], torch.tensor([(a, b) for _, a, b in extra])])
        action, exact, _ = supervise(status, pack, claims[:, 0], claims[:, 1])
        loss = loc + action
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        with torch.no_grad():
            pred = torch.cat(
                [
                    out.role.argmax(1, keepdim=True),
                    out.field.argmax(-1),
                    out.spans.argmax(-1).flatten(1),
                ],
                1,
            )
            counts.update(
                reader=len(rows),
                frame_exact=int((pred == gold).all(1).sum()),
                status=len(claims),
                status_exact=int(exact),
            )
            if step in (1, 10, steps) or step % 200 == 0:
                event = dict(
                    step=step,
                    seconds=round(monotonic() - start, 2),
                    loss=round(float(loss), 6),
                    peak_bytes=psutil.Process().memory_info().peak_wset,
                    **counts,
                )
                print(event, flush=True)
                hist.append(event)
    if seen & blocked:
        raise RuntimeError("leak")
    meta = dict(
        parents=parents,
        sources={k: digest(ROOT / k) for k in (*SOURCES, Path(__file__).name)},
        steps=steps,
        seed=seed,
    )
    with pt.open("xb") as f:
        torch.save(
            dict(
                **meta,
                net=net.state_dict(),
                status=status.state_dict(),
                inputs=sorted(seen),
            ),
            f,
        )
    write_report(
        report,
        dict(
            **meta,
            sha256=digest(pt),
            unique_or_excluded_partner=len(seen),
            training_counts=dict(counts),
            params=sum(p.numel() for p in params),
            history=hist,
            excluded=len(blocked),
            overlap=overlap,
            scope="Joint role, cue and value endpoints plus status. The frozen phase transform preserves existing address geometry. Counts refer to training presentations, not evaluation.",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", default=NAME)
    cli.add_argument("--steps", type=int, default=1550)
    train(**vars(cli.parse_args()))
