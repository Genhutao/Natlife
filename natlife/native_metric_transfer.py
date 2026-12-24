"""Compare calibrated read/write and MAP alternate spans across both sets.

The same weights, empty initial state and live greedy decoder are used for
each run. None of the following cases participates in fitting.
"""

from pathlib import Path
from time import monotonic

import torch

from .native_metric import load
from .native_metric_cases import cases, inputs
from .native_metric_pointer import with_pointer
from .native_metric_probe import check, collect, run_old
from .native_trace_fit import REPORT, ROOT, digest, fingerprint, write_report


@torch.no_grad()
def run():
    torch.set_num_interop_threads(1)
    path = REPORT / "native_metric_transfer.json"
    if path.exists():
        raise FileExistsError(path)
    baseline, models, info, ledger = load()
    start = monotonic()
    initial = baseline.fw.state_digest()
    rows = list(cases())
    covered = {fingerprint(t) for t in inputs()}
    overlap = {k: len(v & covered) for k, v in ledger.items()}
    if any(overlap.values()):
        raise ValueError("overlap", overlap)
    reports = {}
    for name, model in models.items():
        rt = with_pointer(model)
        tests = {}

        def test(label, qs):
            data = check(rt, qs)
            print(name, label, data["stats"], flush=True)
            tests[label] = data

        q = [(r[key], r[value]) for r in rows for key, value in (("ask", "a"), ("contrast", "b"))]
        rt.reset()
        collect(rt, [r["put"] for r in rows])
        test("absent", [(r["contrast"], None) for r in rows])
        collect(rt, [r["second"] for r in rows])
        snapshot = rt.snapshot()
        test("direct", q)
        test("rephrase", [(r[k], r[v]) for r in rows for k, v in (("changed", "a"), ("alternate", "b"))])
        collect(rt, [r["fix"] for r in rows])
        test("revision", [(r[k], r[v]) for r in rows for k, v in (("ask", "z"), ("contrast", "b"))])
        rt.restore(snapshot)
        for _ in range(3):
            rt.advance(1)
            collect(rt, [r[k] for k in ("check", "other") for r in rows])
        rt.advance(24)
        test("spaced", q)
        rt.advance(360)
        test("lost", [(s, None) for s, _ in q])
        reports[name] = tests
    legacy = run_old(with_pointer(models["scalar"]), ledger)
    baseline.reset()
    if baseline.fw.state_digest() != initial:
        raise ValueError("reset")
    sources = {
        k: digest(ROOT / k)
        for k in (
            Path(__file__).name,
            "native_metric_pointer.py",
            "native_metric_probe.py",
            "native_metric.py",
            "native_metric_cases.py",
            "native_revisit.py",
            "native_revisit_probe.py",
            "native_plastic.py",
        )
    }
    write_report(
        path,
        dict(
            weights=info,
            sources=sources,
            overlap=overlap,
            tests=reports,
            scalar_legacy=legacy,
            seconds=round(monotonic() - start, 2),
            reset_verified=True,
        ),
    )


if __name__ == "__main__":
    run()
