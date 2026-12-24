"""Measure actual parameter changes for retractions, old corrections, and replacements."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_amendment_cases import contrasts
from .native_amendment_fit import NAME, PARENT
from .native_coupled import Coupled
from .native_coupled_probe import (
    CARDS,
    PARAPHRASES,
    UNSEEN,
    assertions,
    controls_report,
    cross,
    episode_inputs,
    inputs,
    load,
    manifest,
    overlap,
    paired,
    sources,
)
from .native_trace_fit import REPORT, ROOT, STORE, digest, write_report


def changes(rt, cases):
    details = []

    def changed(before):
        return any(not torch.equal(v, before[k]) for k, v in rt.snapshot().items())

    for kind, positive, negative in cases:
        rt.reset()
        zero = rt.snapshot()
        yes = rt.write(positive)
        accepted = changed(zero)
        saved = rt.snapshot()
        later = rt.write(negative)
        disturbed = changed(saved)
        rt.reset()
        first = rt.write(negative)
        written = changed(zero)
        details.append(
            dict(
                kind=kind,
                positive=positive,
                negative=negative,
                accepted=accepted,
                written=written,
                disturbed=disturbed,
                statuses=[r["status"] for r in (yes, first, later)],
            )
        )
    return dict(
        n=len(details),
        positive=sum(r["accepted"] for r in details),
        false=sum(r["written"] for r in details),
        disturbed=sum(r["disturbed"] for r in details),
        both=sum(r["accepted"] and not r["written"] and not r["disturbed"] for r in details),
        rows=details,
    )


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    dest = REPORT / (NAME + "_probe.json")
    if dest.exists():
        raise FileExistsError(dest)
    if digest(STORE / (PARENT + ".pt")) != manifest(NAME)["continued"]:
        raise RuntimeError("parent drift")
    arms, info, ledger = load(NAME)
    model = Coupled(arms["both"])
    before = Coupled(arms["both"])
    old = torch.load(STORE / (PARENT + ".pt"), weights_only=True, map_location="cpu")
    if not all(torch.equal(v, old["net"][k]) for k, v in model.net.state_dict().items()):
        raise RuntimeError("reader drift")
    before.status = deepcopy(model.status)
    before.status.load_state_dict(old["status"])
    del old
    model.reset()
    original = model.fw.state_digest()
    blocks = dict(
        scope=[s for _, a, b in contrasts() for s in (a, b)],
        old=[s for _, a, b in assertions() for s in (a, b)],
        episodes=episode_inputs(CARDS),
        held=inputs(),
        external=episode_inputs(UNSEEN),
    )
    data = dict(overlap={k: overlap(ledger, v) for k, v in blocks.items()})
    print(data["overlap"], flush=True)
    for k, rt in (("before", before), ("after", model)):
        for name, gen in [("scope", contrasts), ("old", assertions)]:
            result = changes(rt, gen())
            print(k, name, {s: v for s, v in result.items() if s != "rows"}, flush=True)
            data[k + "_" + name] = result
    data["controls"] = controls_report(model)
    print("controls", {k: v["changed"] for k, v in data["controls"].items()}, flush=True)
    for group, cards in [("external", UNSEEN), ("legacy", CARDS), ("paraphrases", PARAPHRASES)]:
        data[group] = paired(model, cards)
        print(group, data[group]["totals"], flush=True)
    data["cross"] = cross(model)
    model.reset()
    if model.fw.state_digest() != original:
        raise RuntimeError("reset")
    extra = (
        "native_amendment_cases.py",
        "native_amendment_fit.py",
        "native_coupled.py",
        "native_coupled_probe.py",
        "native_assertion_probe.py",
        "native_telling_probe.py",
        "native_telling_external.py",
        Path(__file__).name,
    )
    write_report(
        dest,
        dict(
            results=data,
            weights=info,
            sources={**sources(), **{p: digest(ROOT / p) for p in extra}},
            seconds=round(monotonic() - start, 2),
            peak_bytes=psutil.Process().memory_info().peak_wset,
            reset=True,
            scope="Same generator and coupled memory. Current vs older status. Six sets of nouns with shared grammar. Revised non-assertions concern a clause in the same message. They do not request erasing an earlier saved fact. Preexisting author material reused as a regression.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    run()
