"""Reuse the frozen one-attempt protocol with a new reading model and ledger.

The initial experiment pins the runner source hash. Load a private copy of that
module for this run so the original command, results and hashes stay usable.
"""

import argparse
from importlib.util import module_from_spec

import torch

from . import order_run
from .continual import digest
from .order_course import negatives
from .order_fit import MODEL, ROOT, STORE, info
from .order_fragments import fragments
from .order_reader import surface
from .order_varied_fit import CHECKPOINT
from .order_variety import expand


def protocol():
    spec = order_run.__spec__
    private = module_from_spec(spec)
    spec.loader.exec_module(private)
    private.MODEL = CHECKPOINT
    private.SEAL = STORE / "order_varied_seal.json"
    private.RECEIPT = STORE / "order_varied_receipt.json"
    private.DETAIL = STORE / "order_varied_verdicts.json"
    private.REPORT = ROOT / "results/order_varied_program.json"
    return private


def inputs(prog, groups):
    full, course, upstream = prog.programs.snapshot()
    train, denied, _ = expand(negatives(course))
    ck = torch.load(prog.MODEL, map_location="cpu", weights_only=True)
    description = info(upstream, train, denied)
    for name in ("order_variety.py", "order_varied_fit.py"):
        description["files"][name] = digest(ROOT / name)
    meta = ck["report"]
    prog.check(
        meta["meta"] == description and meta["baseline"] == digest(MODEL), "training origin changed"
    )
    old = prog.prior.metadata(upstream)
    backup = prog.prior.load(old)
    prompts = {surface(q) for q, _ in train + fragments()} | {surface(q) for q in denied}
    prog.check(
        all(surface(q) not in prompts for group in groups.values() for q, _ in group),
        "train text repeated",
    )
    means = dict(
        learned=meta,
        model=digest(prog.MODEL),
        prior=digest(prog.prior.MODEL),
        programs=upstream,
        method=backup["architecture"]["selection"],
        support=0.5,
        seed=prog.SEED,
        sources={name: digest(ROOT / name) for name in (*prog.SOURCES, "order_varied_run.py")},
        parent=old,
    )
    return full, train, means, ck["model"], backup


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("seal", "judge", "all", "audit"))
    step = p.parse_args().step
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prog = protocol()
    groups = prog.tasks()
    full, train, meta, model, backup = inputs(prog, groups)
    if step in ("seal", "all"):
        prog.seal(groups, meta, model, backup)
    if step in ("judge", "all", "audit"):
        prog.judge(groups, full, train, meta, model, backup, step == "audit")


if __name__ == "__main__":
    main()
