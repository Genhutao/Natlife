"""Check actual parameter writes and reads, not only the status head."""

from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_assertion_cases import assertions
from .native_assertion_fit import NAME, PARENT
from .native_telling import load
from .native_telling_cases import inputs
from .native_telling_external import UNSEEN
from .native_telling_fit import manifest
from .native_telling_probe import (
    CARDS,
    PARAPHRASES,
    controls_report,
    cross,
    episode_inputs,
    overlap,
    paired,
    sources,
)
from .native_trace_fit import REPORT, ROOT, STORE, digest, write_report


def contrast(rt):
    details = []
    for kind, positive, retraction in assertions():
        rt.reset()
        before = rt.snapshot()
        yes = rt.write(positive)
        accepted = any(not torch.equal(a, before[k]) for k, a in rt.snapshot().items())
        with_fact = rt.snapshot()
        ignored = rt.write(retraction)
        disturbed = any(not torch.equal(a, with_fact[k]) for k, a in rt.snapshot().items())
        rt.reset()
        no = rt.write(retraction)
        written = any(not torch.equal(a, before[k]) for k, a in rt.snapshot().items())
        details.append(
            dict(
                kind=kind,
                accepted=accepted,
                disturbed=disturbed,
                written=written,
                statuses=[yes["status"], ignored["status"], no["status"]],
            )
        )
    return dict(
        total=len(details),
        both=sum(x["accepted"] and not x["written"] and not x["disturbed"] for x in details),
        positive=sum(x["accepted"] for x in details),
        false=sum(x["written"] for x in details),
        disturbed=sum(x["disturbed"] for x in details),
        details=details,
    )


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dst = REPORT / (NAME + "_probe.json")
    if dst.exists():
        raise FileExistsError(dst)
    start = monotonic()
    original = manifest(PARENT)
    if (
        digest(STORE / (PARENT + ".pt")) != original["sha256"]
        or original["sha256"] != manifest(NAME)["continued"]
    ):
        raise RuntimeError("wrong base")
    arms, info, ledger = load(NAME)
    v2 = arms["both"]
    import copy

    v1 = copy.copy(v2)
    v1.status = copy.deepcopy(v2.status)
    old = torch.load(STORE / (PARENT + ".pt"), map_location="cpu", weights_only=True)
    v1.status.load_state_dict(old["status"])
    if not all(torch.equal(v, old["net"][k]) for k, v in v2.net.state_dict().items()):
        raise ValueError("pointer drift")
    del old
    v2.reset()
    initial = v2.fw.state_digest()
    claim_samples = [s for _, a, b in assertions() for s in (a, b)]
    data = dict(
        contrasts=overlap(ledger, claim_samples),
        development=overlap(ledger, episode_inputs(CARDS)),
        held=overlap(ledger, inputs()),
        external=overlap(ledger, episode_inputs(UNSEEN)),
    )
    for tag, rt in (("original", arms["baseline"]), ("joint", v1), ("replay", v2)):
        values = contrast(rt)
        print(tag, {k: v for k, v in values.items() if k != "details"}, flush=True)
        data[tag] = values
    data["controls"] = controls_report(v2)
    print("controls", {k: v["changed"] for k, v in data["controls"].items()}, flush=True)
    for label, cards in (("old", CARDS), ("new", PARAPHRASES), ("independent", UNSEEN)):
        data[label] = paired(v2, cards, True)
        print(label, data[label]["totals"], flush=True)
    data["cross"] = cross(v2)
    v2.reset()
    if v2.fw.state_digest() != initial:
        raise RuntimeError("reset")
    report = dict(
        results=data,
        seconds=round(monotonic() - start, 2),
        peak_bytes=psutil.Process().memory_info().peak_wset,
        verified_reset=True,
        frozen_reader=True,
        weights=info,
        sources={
            **sources(),
            **{
                s: digest(ROOT / s)
                for s in (
                    "native_telling_probe.py",
                    "native_telling_external.py",
                    "native_assertion_fit.py",
                    "native_assertion_cases.py",
                    Path(__file__).name,
                )
            },
        },
        scope="Writes require an actual W1/W2 change. Stability tested with and without a prior statement. Polarity is measured separately from retrieved value. Independent author material is reused here as regression data.",
    )
    write_report(dst, report)
    print("complete", report["seconds"], flush=True)


if __name__ == "__main__":
    run()
