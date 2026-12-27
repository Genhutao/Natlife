"""Compare a single reader with a separately activated revision path.

Reproduce all three curricula before reporting a result. The natural held-out
scores cover attention and request recognition, not the quality of the prose.
"""

import argparse
import json

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_branched import DUAL, OBSERVE, REVISIT, load
from .listening_consolidate import files, teachers
from .listening_course import norm
from .listening_edits import NAME
from .listening_edits_data import blocks as inherited
from .listening_edits_eval import probes, repair_score
from .listening_eval import cases, natural, score
from .listening_joint_eval import timing
from .listening_turns import blocks
from .listening_turns_eval import ASK, KEEP, audit, questions


def assess(name, spec, fold):
    m = load(name)
    stats = score(m, list(cases()))
    return dict(
        parameters=sum(p.numel() for p in m.reader.parameters()),
        groups=stats["groups"],
        errors=stats["errors"],
        repair=repair_score(m.reader),
        questions=questions(m),
        natural=natural(m, spec, fold),
        timing=timing(m, spec, fold),
    )


def evaluate(tag, *, sealed=False):
    if not tag.isalnum():
        raise ValueError("invalid tag")
    name = NAME + tag
    base, later, samples, held = teachers()
    report = ROOT / "results" / ("train_" + name + ".json")
    meta = json.loads(report.read_text("utf8"))
    if (
        meta["sources"] != files()
        or meta["parent"] != OBSERVE
        or meta["revision"] != REVISIT
        or meta["parent_sha256"] != base["sha256"]
        or meta["revision_sha256"] != later["sha256"]
        or meta["teacher"] != base["teacher"]
        or meta["sha256"] != digest(ROOT / "adapters" / (name + ".pt"))
    ):
        raise ValueError("model or curriculum drift")
    probes_by_role = dict(
        event={norm(t) for s in cases() for t in (*s.history, s.ask)},
        edit={norm(row[0]) for _, pair in probes() for row in pair},
        confirmation={norm(t) for t, *_ in ASK} | {norm(t) for t in KEEP},
    )
    audits = {}
    for label, record, source in (
        (OBSERVE, base, inherited), (REVISIT, later, blocks), (name, meta, blocks),
    ):
        a = audit(record, source, samples, held, probes_by_role)
        if any(a["overlap"].values()):
            raise ValueError("authored probes overlap teaching rows")
        audits[label] = dict(**a, weights=record["sha256"])
        print(label, "verified", a["overlap"], flush=True)
    result = {}
    selected = (DUAL, name) if sealed else (OBSERVE, REVISIT, DUAL, name)
    for label in selected:
        values = assess(label, meta["teacher"], int(not sealed))
        result[label] = values
        print(
            label, values["parameters"], values["natural"],
            {k: v["passed"] for k, v in values["groups"].items()},
            {k: v["correct"] for k, v in values["repair"]["categories"].items()},
            dict(values["questions"]), flush=True,
        )
    if not sealed:
        for field in ("groups", "natural", "timing"):
            if result[DUAL][field] != result[OBSERVE][field]:
                raise ValueError("changed event predictions")
        for field in ("repair", "questions"):
            if result[DUAL][field] != result[REVISIT][field]:
                raise ValueError("changed edit predictions")
    deps = (
        "listening_branched", "listening_edits_eval", "listening_turns_eval",
        "listening_consolidate_eval", "listening_eval", "listening_joint_eval",
    )
    body = dict(
        sealed=sealed, checkpoints=audits, teacher=meta["teacher"],
        evaluations=result, code={k + ".py": digest(ROOT / (k + ".py")) for k in deps},
        scope="Matched paired same-provider synthetic stories. Strict source indices and requests in natural. Questions and edits use a supplied previous event. Checks replay the three most recent training stages, not all historical pretraining.",
    )
    out = ROOT / "results" / ("listening_consolidate_" + tag + ("_test" if sealed else "_dev") + ".json")
    with out.open("x", encoding="utf8") as f:
        json.dump(body, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--sealed", action="store_true")
    torch.set_num_threads(1)
    evaluate(**vars(cli.parse_args()))
