"""Fit the final policy only if real training-only execution improved over the baseline."""

import json

import torch

from .compositional_trajectory_run import ROOT, STORE, check
from .continual import digest
from .program_actions_run import snapshot
from .typed_actions_calibrate import PILOT
from .typed_actions_course import EXPERIMENT, development
from .typed_actions_develop import REPORT as DEV_REPORT
from .typed_actions_model import train
from .typed_actions_roles import fit as learn_roles

MODEL = STORE / "typed_actions.pt"
SEAL = STORE / "typed_actions_sealed.json"
FILES = (
    "typed_actions.py",
    "typed_actions_course.py",
    "typed_actions_develop.py",
    "typed_actions_roles.py",
    "typed_actions_model.py",
    "typed_actions_decode.py",
    "typed_actions_select.py",
    "typed_actions_calibrate.py",
    "typed_actions_fit.py",
    "program_actions.py",
    "program_actions_model.py",
    "program_actions_run.py",
    "program_actions_diagnostics.py",
    "induction_interface.py",
    "construct_projection.py",
    "structured_lessons.py",
)


def source_info(upstream):
    return {
        "upstream": upstream,
        "files": {name: digest(ROOT / name) for name in FILES},
        "interventions": digest(EXPERIMENT),
        "development": digest(DEV_REPORT),
        "formal_dev": digest(PILOT),
    }


def failures(row):
    return sum(
        row["status"].get(k, 0)
        for k in ("runtime", "missing", "timeout", "initialization", "syntax")
    )


def qualify():
    scores = json.loads(DEV_REPORT.read_text(encoding="utf8"))["arms"]
    before = scores["previous"]["all"]
    after = scores["typed"]["all"]
    check(
        failures(after) < failures(before)
        and after["passed"] >= before["passed"]
        and after["nonempty"] >= before["nonempty"],
        "no teaching improvement",
    )
    return after


def choose():
    safe = qualify()
    formal = json.loads(PILOT.read_text(encoding="utf8"))
    check(formal["prior"] == digest(DEV_REPORT), "stale calibration")
    head = formal["formal"]["all"]
    return (
        "formal"
        if (
            formal["qualifies"]
            and head["passed"] >= safe["passed"]
            and failures(head) <= failures(safe)
        )
        else "typed"
    )


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if SEAL.exists():
        raise FileExistsError("already sealed")
    print("qualified", qualify(), flush=True)
    _, rows, info = snapshot()
    pilot, _ = development(rows)
    model, stats = train(rows, pilot)
    choice = choose()
    if choice == "formal":
        role = learn_roles(rows)
        model["roles"] = role
        stats["role_model"] = role["stats"]
    stats["selection"] = choice
    tmp = MODEL.with_suffix(".pending")
    torch.save(
        {"model": model, "architecture": stats, "training": source_info(info)}, tmp
    )
    tmp.replace(MODEL)
    print("trained", choice, digest(MODEL), flush=True)


if __name__ == "__main__":
    main()
