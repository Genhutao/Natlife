"""Run the frozen lexical policy with the independently trained span reader.

Use private copies of the original one-shot protocol and lexical driver.
Their existing invocations, prior weights and result paths remain unchanged.
"""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec

import torch

from . import order_token_run
from .continual import digest
from .order_concepts import Decoder, canonical
from .order_concepts_fit import CHECKPOINT, REPORT, curriculum, description
from .order_fit import ROOT
from .order_fragments import fragments
from .order_reader import surface
from .order_varied_run import protocol


def check_disjoint(program, groups, train, denied, dev, outside):
    """No scoring text may repeat training, local clue or validation text."""
    for normalize in (surface, canonical):
        prompts = {normalize(q) for rows in groups.values() for q, _ in rows}
        exposed = {normalize(q) for q, _ in train}
        exposed.update(normalize(q) for q, _ in fragments())
        exposed.update(normalize(q) for q in denied)
        exposed.update(normalize(q) for rows in dev.values() for q, _ in rows)
        exposed.update(normalize(q) for q in outside)
        program.check(prompts.isdisjoint(exposed), "repeated course text")


def inputs(program, groups):
    full, course, upstream = program.programs.snapshot()
    train, denied, dev, outside = curriculum(course)
    source = description(upstream, train, denied, dev, outside)
    stamp = digest(program.MODEL)
    saved = torch.load(program.MODEL, map_location="cpu", weights_only=True)
    report = saved["report"]
    program.check(source == report["meta"], "concept curriculum or source changed")
    program.check(program.load(REPORT) == dict(report, sha256=stamp), "training report changed")
    check_disjoint(program, groups, train, denied, dev, outside)
    old = program.prior.metadata(upstream)
    backup = program.prior.load(old)
    files = (*program.SOURCES, "order_varied_run.py", "order_concepts_run.py")
    meta = dict(
        learned=report,
        training_report=digest(REPORT),
        model=stamp,
        prior=digest(program.prior.MODEL),
        programs=upstream,
        method=backup["architecture"]["selection"],
        support=0.5,
        seed=program.SEED,
        sources={name: digest(ROOT / name) for name in files},
        parent=old,
    )
    return full, train, meta, saved["model"], backup


def driver():
    # Keep token emission, unsupported fallback and both AST screens exactly
    # as before, including the teacher-family exclusion for independent pass.
    spec = order_token_run.__spec__
    private = module_from_spec(spec)
    spec.loader.exec_module(private)
    private.inputs = inputs
    private.Decoder = Decoder
    return private


def run(step):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prog = protocol()
    prog.MODEL = CHECKPOINT
    groups = prog.tasks()
    full, train, meta, model, backup = driver().execution(prog, groups, name="ocstudy")
    prog.REPORT = ROOT / "results" / "order_concepts_program.json"
    if step in ("seal", "all"):
        prog.seal(groups, meta, model, backup)
    if step in ("all", "judge", "audit"):
        prog.judge(groups, full, train, meta, model, backup, step == "audit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("all", "seal", "judge", "audit"))
    run(**vars(parser.parse_args()))
