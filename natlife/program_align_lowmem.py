"""Resource-only launcher for replaying an already frozen program_align experiment.

The original runner includes a fail-fast 8 GiB + headroom check even between
batches. This launcher preserves all model, submission and judge code, with a
different, separately logged resource policy for a shared training machine.
"""

from __future__ import annotations

import argparse
import json
import os
from time import sleep, time_ns

from . import program_align_run as runner
from .program_align_fit import path
from .program_align_guard import available_mib

START_MIB = 8192
PAUSE_MIB = 5120


def checkpoint(extra=0, *, starting=False):
    # The reported Windows free commitment already accounts for this process.
    # This policy uses a fixed floor, independent of the old per-call cushion.
    del extra
    threshold = START_MIB if starting else PAUSE_MIB
    free = available_mib()
    announced = False
    while free is not None and free < threshold:
        if not announced:
            print("waiting for memory", free, "MiB, need", threshold, flush=True)
            announced = True
        sleep(5)
        free = available_mib()
    return free


def execute(tag, suite, stage):
    import torch

    from .continual import digest

    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    initial = checkpoint(starting=True)
    log = path(tag, f"_resources_{time_ns()}.json")
    source = digest(runner.ROOT / "program_align_run.py")
    policy = digest(runner.ROOT / "program_align_lowmem.py")
    with log.open("x", encoding="utf8") as f:
        json.dump(
            {
                "suite": suite,
                "stage": stage,
                "initial_mib": initial,
                "start_mib": START_MIB,
                "pause_mib": PAUSE_MIB,
                "runner": source,
                "policy": policy,
                "threads": torch.get_num_threads(),
            },
            f,
            indent=2,
        )
    # Only the runtime budget callback changes. The runner still verifies every
    # original source digest, rebuilds the writer, and enforces the original seals.
    original_budget = runner.guard
    runner.guard = checkpoint
    try:
        for step in [stage] if stage else ("seal", "judge", "audit"):
            for group in [suite] if suite else runner.SUITES:
                seal, receipt, summary = runner.artifacts(tag, group)
                if stage is None and (
                    (step == "seal" and seal.exists() and receipt.exists())
                    or (step == "judge" and summary.exists())
                ):
                    continue
                print(step, group, "free MiB", checkpoint(), flush=True)
                runner.execute(tag, group, step)
    finally:
        runner.guard = original_budget
    if (
        digest(runner.ROOT / "program_align_run.py") != source
        or digest(runner.ROOT / "program_align_lowmem.py") != policy
    ):
        raise ValueError("runner or resource policy drift")
    print("verified resource log", log.name, digest(log), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--suite", choices=runner.SUITES)
    cli.add_argument("--stage", choices=("seal", "judge", "audit"))
    execute(**vars(cli.parse_args()))
