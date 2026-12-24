"""Evaluate polarity, content binding and full-vocabulary generation together."""

import argparse
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_assertion_probe import (
    CARDS,
    PARAPHRASES,
    UNSEEN,
    assertions,
    contrast,
    controls_report,
    cross,
    episode_inputs,
    inputs,
    overlap,
    paired,
    sources,
)
from .native_commitment_fit import NAME, PARENT
from .native_coupled import MATCH, Coupled
from .native_plastic import FLOOR, GROUP, retention
from .native_telling import load
from .native_telling_cases import reports
from .native_telling_fit import manifest
from .native_trace_fit import REPORT, ROOT, STORE, digest, write_report
from .twin_probe import strict


def conditions(model, parent):
    material = list(reports())
    model.reset()
    for i in range(1, 5):
        if i > 1:
            model.advance(1)
        for r in material:
            model.write(r["day" + str(i)])
    model.advance(24)
    state = model.snapshot()
    _, fast, slow, _ = model.columns()
    active = (retention(fast, slow) >= FLOOR).nonzero().flatten()
    before = model.support()[active]
    result = {}
    for name in ("intact", "swap", "weaken", "remove", "swap_wait", "reexposed"):
        model.reset()
        model.restore(state)
        m = model.memory
        v = (m.live_W2 - m.W2_init).reshape(-1, GROUP, m.live_W2.shape[-1])
        if name in ("swap", "swap_wait", "reexposed"):
            v[active] = v[active.roll(1)]
        if name == "weaken":
            v[active] *= 0.35
        if name == "remove":
            v[active] = 0.0
        if name != "intact":
            m.live_W2.copy_(m.W2_init + v.reshape_as(m.live_W2))
        if name == "swap_wait":
            model.advance(1)
        if name == "reexposed":
            for r in material:
                model.write(r["day1"])
        snap = model.snapshot()
        signals = model.support()[active]
        rows = []
        for item in material:
            question = item["direct"]
            prior = parent.read(question)
            output = model.generate(question)
            rows.append(
                dict(
                    question=question,
                    prior=bool(prior.evidence),
                    answer=output["text"],
                    field=output["field"],
                    action=output["action"],
                    known=output["grounded"],
                    correct=output["grounded"] and strict(output["text"]) == item["expected"],
                )
            )
        if any(not torch.equal(v, snap[k]) for k, v in model.snapshot().items()):
            raise RuntimeError("mutating read")
        result[name] = dict(
            n=len(rows),
            prior_claims=sum(r["prior"] for r in rows),
            claims=sum(r["known"] for r in rows),
            correct=sum(r["correct"] for r in rows),
            range=[float(signals.min()), float(signals.max())],
            rows=rows,
        )
        print(name, {k: v for k, v in result[name].items() if k != "rows"}, flush=True)
    return dict(
        initial_support=float(before.min()), active=len(active), threshold=MATCH, conditions=result
    )


@torch.no_grad()
def run(tag):
    if not tag.isalnum():
        raise ValueError(tag)
    dst = REPORT / (NAME + "_" + tag + ".json")
    if dst.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    if digest(STORE / (PARENT + ".pt")) != manifest(NAME)["continued"]:
        raise RuntimeError("changed parent")
    arms, info, ledger = load(NAME)
    parent = arms["both"]
    rt = Coupled(parent)
    old = torch.load(STORE / (PARENT + ".pt"), weights_only=True, map_location="cpu")
    if not all(torch.equal(v, old["net"][k]) for k, v in rt.net.state_dict().items()):
        raise RuntimeError("reader changed")
    del old
    rt.reset()
    initial = rt.fw.state_digest()
    blocks = [
        inputs(),
        episode_inputs(CARDS),
        episode_inputs(UNSEEN),
        (s for _, a, b in assertions() for s in (a, b)),
    ]
    data = dict(overlap=[overlap(ledger, g) for g in blocks])
    data["polarities"] = contrast(rt)
    print({k: v for k, v in data["polarities"].items() if k != "details"}, flush=True)
    data["controls"] = controls_report(rt)
    print("controls", {k: v["changed"] for k, v in data["controls"].items()}, flush=True)
    data["binding"] = conditions(rt, parent)
    for key, cards in (("independent", UNSEEN), ("new", PARAPHRASES), ("old", CARDS)):
        data[key] = paired(rt, cards)
        print(key, data[key]["totals"], flush=True)
    data["cross"] = cross(rt)
    rt.reset()
    if initial != rt.fw.state_digest():
        raise RuntimeError("reset")
    extra = (
        "native_telling_external.py",
        "native_telling_probe.py",
        "native_commitment_fit.py",
        "native_coupled.py",
        "native_assertion_probe.py",
        Path(__file__).name,
    )
    report = dict(
        results=data,
        weights=info,
        sources={**sources(), **{k: digest(ROOT / k) for k in extra}},
        seconds=round(monotonic() - start, 2),
        peak_bytes=psutil.Process().memory_info().peak_wset,
        reset=True,
        scope="Independent author items reused as regression. Value stress tests preserve W1 and alter live W2 only. The comparison reader on the same altered matrices measures address support, not exact text.",
    )
    write_report(dst, report)
    print("done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
