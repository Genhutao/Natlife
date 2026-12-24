"""Compare actual writes and prompted recalls with and without span selection."""

from collections import Counter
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
from .native_revision_probe import pairs
from .native_span import DECISIONS, NAME, PARENT, AssertionScope, Scoped
from .native_span_cases import trials
from .native_telling_probe import strict


def models():
    readers, info, ledger = load(PARENT)
    body = readers["both"]
    cfg = manifest(NAME)
    pt = STORE / (NAME + ".pt")
    if digest(pt) != cfg["sha256"] or info["telling"] != cfg["parent"]:
        raise RuntimeError("drift")
    for f, h in cfg["sources"].items():
        if digest(ROOT / f) != h:
            raise RuntimeError(f)
    state = torch.load(pt, map_location="cpu", weights_only=True)
    if state["labels"] != DECISIONS or state["parent"] != cfg["parent"]:
        raise RuntimeError("incompatible observation")
    model = AssertionScope(body.status)
    model.load_state_dict(state["scope"])
    ledger["selection"] = set(state["inputs"])
    info["selection"] = cfg["sha256"]
    return Coupled(body), Scoped(body, model.eval().requires_grad_(False)), info, ledger


def probe(model):
    stats = Counter()
    rows = []
    for k, event, span, value, q in trials():
        model.reset()
        before = model.snapshot()
        receipt = model.write(event)
        saved = model.snapshot()
        changed = any(not torch.equal(v, before[key]) for key, v in saved.items())
        model.reset()
        model.restore(saved)
        answer = model.generate(q)
        selected = receipt.get("bounds")
        chosen = (
            event[slice(*selected)]
            if selected
            else ""
            if receipt.get("selection") == "unsupported"
            else event
        )
        exact = answer["grounded"] and strict(answer["text"]) == value and bool(value)
        stats.update(
            n=1,
            target=int(bool(value)),
            selected=int(chosen == span and bool(value)),
            written=int(changed and bool(value)),
            supported=int(bool(value) and answer["grounded"]),
            exact=int(exact),
            wrong=int(bool(value) and answer["grounded"] and not exact),
            negative=int(not value),
            false_write=int(not value and changed),
            false_claim=int(not value and answer["grounded"]),
        )
        rows.append(
            dict(
                group=k,
                text=event,
                expected=span,
                chosen=chosen,
                written=changed,
                question=q,
                answer=answer["text"],
                value=value,
                grounded=answer["grounded"],
                status=receipt["status"],
                fields=receipt["fields"],
            )
        )
    return dict(totals=stats, rows=rows)


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    start = monotonic()
    dest = REPORT / (NAME + "_probe.json")
    if dest.exists():
        raise FileExistsError(dest)
    prior, learner, info, ledger = models()
    prior.reset()
    zero = prior.fw.state_digest()
    blocks = dict(
        scope=[s for _, a, b in contrasts() for s in (a, b)],
        old=[s for _, a, b in assertions() for s in (a, b)],
        revision=[s for _, a, b in pairs() for s in (a, b)],
        clauses=[t for _, t, *_ in trials()],
        episodes=episode_inputs(CARDS),
        held=inputs(),
        external=episode_inputs(UNSEEN),
    )
    data = dict(overlap={k: overlap(ledger, v) for k, v in blocks.items()})
    print("overlap", {k: sum(x["counts"].values()) for k, x in data["overlap"].items()}, flush=True)
    for tag, m in [("before", prior), ("after", learner)]:
        for name, gen in [("scope", contrasts), ("old", assertions), ("revision", pairs)]:
            result = changes(m, gen())
            print(tag, name, {k: v for k, v in result.items() if k != "rows"}, flush=True)
            data[tag + "_" + name] = result
        data[tag + "_clauses"] = probe(m)
        print(tag, data[tag + "_clauses"]["totals"], flush=True)
    data["controls"] = controls_report(learner)
    print("controls", {k: v["changed"] for k, v in data["controls"].items()}, flush=True)
    for group, cards in [("external", UNSEEN), ("legacy", CARDS), ("paraphrases", PARAPHRASES)]:
        data[group] = paired(learner, cards)
        print(group, data[group]["totals"], flush=True)
    data["cross"] = cross(learner)
    learner.reset()
    if learner.fw.state_digest() != zero:
        raise RuntimeError("not reset")
    extra = (
        "native_revision_probe.py",
        "native_revision_pairs.py",
        "native_amendment_cases.py",
        "native_amendment_probe.py",
        "native_span_cases.py",
        "native_span.py",
        "native_coupled.py",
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
            scope="Paired full-turn vs observation focus. Reads see restored weights and only the probe question. 8 recurring syntax families with 6 object-location triples, not 48 independent paraphrases. Earlier negatives and author material are regression.",
        ),
    )
    print("done", flush=True)


if __name__ == "__main__":
    run()
