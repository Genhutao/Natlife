"""Test reporting and perception against matched v6 decisions, writes and retrievals."""

from collections import Counter
from pathlib import Path
from time import monotonic

import torch

from .native_span_diagnostics import check, observe, recover, scenes
from .native_span_probe import (
    CARDS,
    DECISIONS,
    PARAPHRASES,
    REPORT,
    ROOT,
    STORE,
    UNSEEN,
    AssertionScope,
    Scoped,
    assertions,
    changes,
    contrasts,
    controls_report,
    cross,
    digest,
    episode_inputs,
    inputs,
    manifest,
    models,
    overlap,
    paired,
    pairs,
    probe,
    sources,
    strict,
    trials,
    write_report,
)
from .native_span_probe import NAME as PREVIOUS
from .native_witness_cases import fresh
from .native_witness_fit import NAME


def setup():
    _, prior, info, ledger = models()
    cfg = manifest(NAME)
    pt = STORE / (NAME + ".pt")
    if (
        digest(pt) != cfg["sha256"]
        or info["selection"] != cfg["continued"]
        or info["telling"] != cfg["parent"]
    ):
        raise RuntimeError("witness drift")
    for f, h in cfg["sources"].items():
        if digest(ROOT / f) != h:
            raise RuntimeError(f)
    state = torch.load(pt, map_location="cpu", weights_only=True)
    if (
        state["labels"] != DECISIONS
        or state["parent"] != cfg["parent"]
        or state["continued"] != cfg["continued"]
    ):
        raise RuntimeError("wrong parent")
    layer = AssertionScope(prior.status)
    layer.load_state_dict(state["scope"])
    ledger["continued"] = set(state["inputs"])
    if not ledger["selection"] <= ledger["continued"]:
        raise RuntimeError("lost training records")
    info["continued"] = cfg["sha256"]
    return prior, Scoped(prior, layer.eval().requires_grad_(False)), info, ledger


def confirmation(model):
    counts = Counter()
    rows = []
    for k, s, span, value, q in fresh():
        model.reset()
        before = model.snapshot()
        obs = observe(model, s)
        changed = any(not torch.equal(v, before[key]) for key, v in model.snapshot().items())
        a = recover(model, [q])[0]
        good = a["grounded"] and bool(value) and strict(a["text"]) == value
        counts.update(
            n=1,
            target=int(bool(value)),
            written=int(bool(value) and changed),
            selected=int(bool(value) and span == obs["focus"]),
            negative=int(not value),
            exact=int(good),
            supported=int(bool(value) and a["grounded"]),
            false_claim=int(not value and a["grounded"]),
            false_write=int(not value and changed),
        )
        rows.append(
            dict(
                **obs,
                group=k,
                question=q,
                expected=span,
                value=value,
                answer=a["text"],
                grounded=a["grounded"],
                changed=changed,
                correct=good,
            )
        )
    return dict(totals=counts, rows=rows)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    dest = REPORT / (NAME + "_probe.json")
    if dest.exists():
        raise FileExistsError(dest)
    prior, learner, info, ledger = setup()
    prior.reset()
    zero = prior.fw.state_digest()
    groups = dict(
        statements=[t for fn in (contrasts, assertions, pairs) for _, a, b in fn() for t in (a, b)],
        old=[t for _, t, *_ in trials()],
        fresh=[t for _, s, _, _, q in fresh() for t in (s, q)],
        swap=[t for *_, items in scenes() for x in items for t in x[:2]],
        episodes=episode_inputs(CARDS),
        held=inputs(),
        external=episode_inputs(UNSEEN),
    )
    data = dict(overlap={k: overlap(ledger, values) for k, values in groups.items()})
    print("overlap", {k: sum(v["counts"].values()) for k, v in data["overlap"].items()}, flush=True)
    for tag, model in (("before", prior), ("after", learner)):
        data[tag + "_fresh"] = confirmation(model)
        print(tag, "fresh", data[tag + "_fresh"]["totals"], flush=True)
    for name, gen in [("scope", contrasts), ("old", assertions), ("revision", pairs)]:
        result = changes(learner, gen())
        data[name] = result
        print(name, {k: v for k, v in result.items() if k != "rows"}, flush=True)
    data["clauses"] = probe(learner)
    print("clauses", data["clauses"]["totals"], flush=True)
    data["swap"] = check(learner)
    print("swap", data["swap"]["totals"], flush=True)
    data["controls"] = controls_report(learner)
    print("controls", {k: v["changed"] for k, v in data["controls"].items()}, flush=True)
    for group, cards in [("external", UNSEEN), ("legacy", CARDS), ("paraphrases", PARAPHRASES)]:
        data[group] = paired(learner, cards)
        print(group, data[group]["totals"], flush=True)
    data["cross"] = cross(learner)
    learner.reset()
    if learner.fw.state_digest() != zero:
        raise RuntimeError("reset")
    extra = [
        Path(__file__).name,
        "native_span_probe.py",
        "native_span_diagnostics.py",
        "native_coupled.py",
        "native_telling_probe.py",
        "native_telling_external.py",
        "native_witness_cases.py",
        "native_revision_probe.py",
        "native_revision_pairs.py",
        "native_amendment_probe.py",
        "native_amendment_cases.py",
        "native_span_cases.py",
        "native_span.py",
    ]
    write_report(
        dest,
        dict(
            results=data,
            weights=info,
            sources={**sources(), **{f: digest(ROOT / f) for f in extra}},
            seconds=round(monotonic() - start, 2),
            reset=True,
            prior=PREVIOUS,
            scope="Confirmation set aside before v7 training. All older suites including both-object swaps are development regressions after error analysis. Eight objects, six forms on the new set. No semantic equivalence credit.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    run()
