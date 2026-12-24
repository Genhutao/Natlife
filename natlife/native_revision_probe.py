"""Compare the stable parent with the paired model on three sets of contrasts."""

from copy import deepcopy
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_amendment_probe import (
    CARDS,
    PARAPHRASES,
    REPORT,
    ROOT,
    STORE,
    UNSEEN,
    Coupled,
    assertions,
    changes,
    contrasts,
    controls_report,
    cross,
    digest,
    episode_inputs,
    inputs,
    load,
    manifest,
    overlap,
    paired,
    sources,
    write_report,
)
from .native_revision_fit import NAME, PARENT
from .native_revision_pairs import pairs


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
        revision=[s for _, a, b in pairs() for s in (a, b)],
        old=[s for _, a, b in assertions() for s in (a, b)],
        episodes=episode_inputs(CARDS),
        held=inputs(),
        external=episode_inputs(UNSEEN),
    )
    data = dict(overlap={k: overlap(ledger, v) for k, v in blocks.items()})
    print(data["overlap"], flush=True)
    for k, rt in (("before", before), ("after", model)):
        for name, gen in [("scope", contrasts), ("old", assertions), ("revision", pairs)]:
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
        "native_revision_fit.py",
        "native_revision_pairs.py",
        "native_amendment_probe.py",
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
            scope="Same generator and coupled memory. V3 and V5. Added third set before training. Six sets of nouns with shared grammar. Revised non-assertions concern a clause in the same message. They do not request erasing an earlier saved fact. Preexisting author material reused as a regression.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    run()
