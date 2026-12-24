"""Frozen evidence network, two cue encoders, held-out confirmation and corrections.

Only evaluation inspects endpoint errors. These labels are never arguments
to the prediction, fast weights, speech-act reader or decoder.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import psutil
import torch

from .native_alignment_probe import inputs as transfer
from .native_alignment_probe import missing, negatives, paired
from .native_balance_cases import inputs as temporal
from .native_balance_cases import trials, unreal
from .native_confirm_cases import inputs as revised
from .native_confirm_cases import scenes
from .native_confirm_probe import assess, disturbed
from .native_evidence import ACTIONS, FIELDS, Evidence, Expression, Status
from .native_evidence_cases import controls
from .native_evidence_cases import inputs as fresh
from .native_evidence_probe import challenge, inert, inventory, other
from .native_plastic import load as load_plastic
from .native_plastic_probe import checksums, cold_test, historical, save_cold
from .native_trace import batch
from .native_trace_fit import REPORT, ROOT, STORE, digest, fingerprint, write_report
from .native_trace_probe import ablations, histories, summary
from .native_visit_cases import inputs as protected
from .native_visit_cases import visits
from .spoken_holdout import negatives as original


def load(tag):
    if not tag.isalnum():
        raise ValueError("tag")
    rt, info, ledger = load_plastic(tag)
    weights = STORE / "confirmation9.pt"
    cfg = json.loads((REPORT / "train_confirmation9.json").read_text(encoding="utf8"))
    parent = json.loads((REPORT / "native_trace_fit_v7.json").read_text(encoding="utf8"))
    meta = json.loads((REPORT / ("native_trace_fit_" + tag + ".json")).read_text(encoding="utf8"))
    if digest(weights) != cfg["sha256"] or parent["sha256"] != cfg["parent"]:
        raise ValueError("unexpected evidence weights")
    if info["trace"] != cfg["parent"] and meta["info"]["parent"] != cfg["parent"]:
        raise ValueError("requires the v7 encoder or a direct descendant")
    for table in (meta["info"]["training_inputs"], cfg["sources"]):
        for k, h in table.items():
            if digest(ROOT / k) != h:
                raise ValueError("changed training source " + k)
    raw = torch.load(weights, map_location="cpu", weights_only=True)
    if raw["schema"] != (ACTIONS, FIELDS):
        raise ValueError("incompatible model")
    status = Status(rt.net)
    expression = Expression()
    status.load_state_dict(raw["status"], strict=True)
    expression.load_state_dict(raw["expression"], strict=True)
    status.eval().requires_grad_(False)
    expression.eval().requires_grad_(False)
    info.update(evidence=cfg["sha256"])
    ledger.update(auxiliary=set(raw["inputs"]))
    return Evidence(rt.fw, rt.net, status, expression), info, ledger


def measure(rt, rows, field, goal):
    # Diagnostic only. Content still comes from a soft pointer + W1/W2.
    texts = [x[field] for x in rows]
    pred = rt.net(batch(rt.fw.tokenizer, texts))
    records = []
    for row, sample, spans in zip(rows, texts, pred.spans[:, 0].argmax(-1), strict=True):

        def characters(bounds):
            start, end = map(int, bounds)
            return sample[start - 1 : end] if start > 0 and end >= start else ""

        name = characters(spans[0])
        value = characters(spans[2])
        records.append(
            dict(
                text=sample,
                entity=name,
                value=value,
                entity_ok=name == row["thing"],
                value_ok=value == row[goal],
            )
        )
    return dict(
        rows=records,
        objects=sum(x["entity_ok"] for x in records),
        places=sum(x["value_ok"] for x in records),
    )


def old_material():
    for x, a, b, w, c, u, q, alt, n in scenes():
        yield dict(
            thing=x,
            location=a,
            changed=b,
            put=w,
            verify=c,
            revision=u,
            question=q,
            neighbour=n,
            alternate=alt,
        )


def write_state(rt, rows, form, mode):
    rt.reset()
    notes = []
    for i in range(1 if mode == "one" else 4):
        if i and mode == "spaced":
            rt.advance(1)
        notes.append([rt.write(x[form if i else "put"]) for x in rows])
    return notes


def snapshot(rt, scope, visible):
    files = {}
    for k, rows in visible.items():
        path = STORE / (scope + "_" + k + ".pt")
        if path.exists():
            raise FileExistsError(path)
        writes = write_state(rt, rows, "verify", "spaced")
        with path.open("xb") as f:
            torch.save(rt.snapshot(), f)
        files[k] = dict(sha256=digest(path), writes=writes)
    return files


def describe(k, test):
    stats = test["stats"]
    print(k, stats.get("correct"), stats["grounded"], stats["decisions"], flush=True)


def series(rt, rows, path, seal, legacy):
    endpoints = {
        k: measure(rt, rows, k, target)
        for k, target in (("put", "location"), ("verify", "location"), ("revision", "changed"))
    }
    print("pointers", [(k, v["objects"], v["places"]) for k, v in endpoints.items()], flush=True)
    if digest(path) != seal["sha256"]:
        raise ValueError("changed cold weights")
    rt.restore(torch.load(path, map_location="cpu", weights_only=True))
    rt.advance(24)
    cold = assess(rt, rows, "question", "location")
    describe("varied 24", cold)
    results = dict(varied=cold)
    initial = None
    for key, mode, form in (
        ("one", "one", "put"),
        ("repeated", "same", "verify"),
        ("exact", "spaced", "put"),
    ):
        notes = write_state(rt, rows, form, mode)
        if key == "one":
            initial = rt.snapshot()
            for label, query, target in (
                ("direct", "question", "location"),
                ("alternate", "alternate", "location"),
                ("neighbour", "neighbour", None),
            ):
                results[label] = assess(rt, rows, query, target)
                describe(label, results[label])
        rt.advance(24)
        results[key] = dict(**assess(rt, rows, "question", "location"), writes=notes)
        describe(key, results[key])
    rt.restore(initial)
    corrections = [rt.write(row["revision"]) for row in rows]
    results["corrected"] = dict(**assess(rt, rows, "question", "changed"), writes=corrections)
    describe("corrected", results["corrected"])
    values = dict(material=rows, endpoints=endpoints, results=results)
    if legacy:
        values["withdrawals"] = disturbed(rt, initial, list(scenes()))
        print(
            "withdrawals", values["withdrawals"]["changes"], values["withdrawals"]["correct"], flush=True
        )
    return values


def regress(rt, ledger, path):
    cold = cold_test(rt, path, list(trials())[:12])
    fake = dict(
        legacy=inert(rt, (("legacy", x) for x in original())),
        first=negatives(rt),
        temporal=inert(rt, unreal()),
        fresh=inert(rt, controls()),
    )
    chat = other(rt)
    related = missing(rt)
    absent = inventory([x["reply"] for row in related["rows"] for x in row["absent"]])
    print(
        "regression",
        [(k, x["scores"]["correct"]) for k, x in cold.items()],
        [(k, x["changed"]) for k, x in fake.items()],
        absent,
        flush=True,
    )
    swap = challenge(rt)
    transfer = paired(rt)
    groups = historical(rt, ledger)
    scores = {k: summary(rows) for k, rows in groups.items()}
    print("pairs", transfer["scores"], [(k, s["both"]) for k, s in scores.items()], flush=True)
    ablate = ablations(rt, groups["related"][:6] + groups["new"][:6])
    history = histories(rt, ledger)
    return dict(
        cold=cold,
        controls=fake,
        other=chat,
        neighbours=related,
        unknown=absent,
        swaps=swap,
        transfer=transfer,
        groups=groups,
        scores=scores,
        ablations=ablate,
        history=history,
    )


@torch.no_grad()
def run(tag, cold=False, regression=False):
    if not tag.isalnum() or (cold and regression):
        raise ValueError("options")
    start = monotonic()
    scope = "native_visit_" + tag
    seal = STORE / (scope + "_prepared.json")
    path = STORE / (scope + "_old.pt")
    out = REPORT / (scope + ("_regression" if regression else "") + ".json")
    if out.exists() or cold and seal.exists():
        raise FileExistsError(out)
    rt, info, ledger = load(tag)
    hashes = checksums()
    for n in (
        Path(__file__).name,
        "native_evidence.py",
        "native_evidence_probe.py",
        "native_confirm_probe.py",
        "native_confirm_cases.py",
        "native_visit_cases.py",
    ):
        hashes[n] = digest(ROOT / n)
    material = {
        n: {fingerprint(t) for t in g()}
        for n, g in (
            ("original", transfer),
            ("temporal", temporal),
            ("fresh", fresh),
            ("revised", revised),
            ("visits", protected),
        )
    }
    overlaps = {n: {k: len(v & xs) for k, xs in material.items()} for n, v in ledger.items()}
    if any(i for row in overlaps.values() for i in row.values()):
        raise ValueError("held-out input")
    meta = dict(
        weights=info, overlaps=overlaps, sources=hashes, counts={n: len(v) for n, v in material.items()}
    )
    groups = dict(before=list(old_material()), after=list(visits()))
    if cold:
        save_cold(rt, path)
        records = snapshot(rt, scope, groups)
        write_report(
            seal,
            dict(
                metadata=meta,
                files=records,
                original=[digest(path), digest(path.with_suffix(".spaced.pt"))],
            ),
        )
        print("prepared", tag, flush=True)
        return
    sealed = json.loads(seal.read_text(encoding="utf8"))
    if sealed["metadata"] != meta or sealed["original"] != [
        digest(path),
        digest(path.with_suffix(".spaced.pt")),
    ]:
        raise ValueError("sealed context changed")
    base = rt.fw.state_digest()
    if regression:
        result = regress(rt, ledger, path)
    else:
        result = {
            k: series(rt, rows, STORE / (scope + "_" + k + ".pt"), sealed["files"][k], k == "before")
            for k, rows in groups.items()
        }
        result.update(saved=sealed["files"])
    rt.reset()
    if rt.fw.state_digest() != base:
        raise RuntimeError("initial state changed")
    mem = psutil.Process().memory_info()
    write_report(
        out,
        dict(
            **meta,
            seal=digest(seal),
            **result,
            reset_verified=True,
            resources=dict(
                threads=torch.get_num_threads(),
                seconds=round(monotonic() - start, 2),
                peak_bytes=getattr(mem, "peak_wset", mem.rss),
            ),
        ),
    )
    print("complete", out.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--cold", action="store_true")
    p.add_argument("--regression", action="store_true")
    run(**vars(p.parse_args()))
