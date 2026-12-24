"""Additional development diagnostics. Never used as training prompts."""

from pathlib import Path
from time import monotonic

import torch

from .native_metric import load
from .native_metric_pointer import with_pointer
from .native_metric_probe import check, collect, run_old
from .native_trace_fit import REPORT, ROOT, digest, fingerprint, write_report
from .native_visit_probe import old_material


@torch.no_grad()
def run():
    torch.set_num_interop_threads(1)
    path = REPORT / "native_metric_pointer.json"
    if path.exists():
        raise FileExistsError(path)
    t = monotonic()
    baseline, models, info, ledger = load()
    initial = baseline.fw.state_digest()
    candidate = with_pointer(models["metric"])
    legacy = run_old(candidate, ledger)
    xs = list(old_material())
    first = [x["put"] for x in xs]
    second = [f"我把{x['thing']}架放在{x['changed']}了。" for x in xs]
    queries = [(x[k], x[v]) for x in xs for k, v in (("question", "location"), ("neighbour", "changed"))]
    covered = {fingerprint(t) for t in first + second + [q for q, _ in queries]}
    overlap = {k: len(v & covered) for k, v in ledger.items()}
    if any(overlap.values()):
        raise ValueError("overlap", overlap)
    tests = {}
    for key, writer, reader in (
        ("cosine", baseline, baseline),
        ("read_only", baseline, candidate),
        ("write_only", candidate, baseline),
        ("both", candidate, candidate),
        ("scalar", models["scalar"], with_pointer(models["scalar"])),
    ):
        writer.reset()
        collect(writer, first)
        writes = collect(writer, second)
        result = check(reader, queries)
        print(key, writes, result["stats"], flush=True)
        tests[key] = dict(writes=writes, **result)
    baseline.reset()
    if baseline.fw.state_digest() != initial:
        raise RuntimeError("reset")
    sources = {
        n: digest(ROOT / n)
        for n in (
            Path(__file__).name,
            "native_metric_pointer.py",
            "native_metric_probe.py",
            "native_metric.py",
            "native_revisit_probe.py",
            "native_revisit.py",
        )
    }
    write_report(
        path,
        dict(
            sources=sources,
            weights=info,
            legacy=legacy,
            first=first,
            second=second,
            tests=tests,
            overlap=overlap,
            seconds=round(monotonic() - t, 2),
            reset_verified=True,
        ),
    )


if __name__ == "__main__":
    run()
