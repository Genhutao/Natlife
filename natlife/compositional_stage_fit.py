"""Fit historical grammar ensembles. No external statements or evaluation programs used here."""

from collections import Counter
from dataclasses import asdict, replace
from random import Random

import torch

from . import compositional_stage as alignment
from . import compositional_stage_tree as trees
from .compositional_junction_run import stamp
from .concept_train import ROOT
from .continual import digest
from .induction_eval import commit
from .induction_probe import rename
from .induction_train import corpus
from .program_provenance import structural

STORE = ROOT / "adapters"
MODEL = STORE / "compositional_junction_stages.pt"
SUMMARY = ROOT / "results/compositional_junction_stages.json"
FILES = (
    "compositional_stage.py",
    "compositional_stage_tree.py",
    "compositional_stage_fit.py",
    "compositional_junction.py",
    "compositional_junction_run.py",
    "induction_train.py",
    "induction_codec.py",
    "induction_sections.py",
    "induction_probe.py",
    "program_model.py",
    "program_provenance.py",
    "construct_projection.py",
    "construct_structure.py",
)


def manifest():
    return {p: digest(ROOT / p) for p in FILES}


def unique(rows):
    programs = {}
    for r in rows:
        prior = programs.get(r.label)
        if prior is None:
            programs[r.label] = r
        else:
            prompts = list(dict.fromkeys([*prior.statements, *r.statements]))
            programs[r.label] = replace(prior, statements=prompts)
    return list(programs.values())


def groups(name, rows):
    result = []
    for p in rows:
        for q in p.statements:
            result.append((p, rename(q, p.source, 17311 + len(result)) if name == "renamed" else q))
    if name == "counterfactual":
        rng = Random(71239)
        alternatives = []
        for p, _ in result:
            candidates = [s for other, s in result if p.label != other.label and p.argc == other.argc]
            if candidates:
                alternatives.append((p, rng.choice(candidates)))
        result = alternatives
    return result


def screen(rows):
    # Penalize an erroneous confident takeover more than an abstention.
    # Equal scores are never split across accepted and rejected sets.
    changes = Counter()
    for _, margin, correct in rows:
        if margin > 0:
            changes[margin] += 1 if correct else -4
    best = acc = 0
    gate = 1e6
    for key in sorted(changes, reverse=True):
        acc += changes[key]
        if acc > best:
            best = acc
            gate = key
    return gate


def predictions(ensemble, texts, shared=True, intervene=False):
    line = ensemble["tree"]
    derived = list(line.generate(texts, shared=shared, intervene=intervene))
    aligned = alignment.propose(ensemble["alignment"], texts)
    return dict(tree=[(s, m) for s, m, _, _ in derived], alignment=aligned)


def compare(items, estimates):
    result = {}
    for name, items_out in estimates.items():
        out = []
        for (p, _), (source, margin) in zip(items, items_out, strict=True):
            label = structural(source) if source else None
            out.append((label, float(margin), label == p.label))
        result[name] = out
    return result


def metrics(items, pred, gate):
    take = [(l, s, c) for l, s, c in pred if l and s >= gate]
    return dict(
        prompts=len(items),
        programs=len({r.label for r, q in items}),
        valid=sum(bool(l) for l, s, c in pred),
        structural=sum(c for l, s, c in pred),
        accepted=len(take),
        correct=sum(c for l, s, c in take),
        false_accepts=sum(not c for l, s, c in take),
    )


def evaluate(ensemble, rows):
    stats = {}
    full = groups("original", rows)
    full_pred = compare(full, predictions(ensemble, [q for _, q in full]))
    gates = ensemble["gates"]
    for key in ("original", "renamed", "counterfactual", "no_shared", "change_first"):
        items = full if key in ("original", "no_shared", "change_first") else groups(key, rows)
        raw = (
            full_pred
            if key == "original"
            else compare(
                items,
                predictions(
                    ensemble,
                    [q for _, q in items],
                    shared=key != "no_shared",
                    intervene=key == "change_first",
                ),
            )
        )
        stats[key] = {}
        for name, pred in raw.items():
            if name == "alignment" and key in ("no_shared", "change_first"):
                continue
            val = metrics(items, pred, gates[name])
            if key in ("renamed", "no_shared", "change_first"):
                val["different"] = sum(a[0] != b[0] for a, b in zip(full_pred[name], pred, strict=True))
                val["robust_exact"] = sum(
                    a[2] and b[2] for a, b in zip(full_pred[name], pred, strict=True)
                )
            stats[key][name] = val
    return stats


@torch.inference_mode()
def train():
    sources = manifest()
    train, held = corpus()
    if {x.label for x in train} & {x.label for x in held}:
        raise ValueError("validation crosses training")
    calibration = [r for r in held if int(r.label, 16) % 30 == 0]
    assessment = [r for r in held if int(r.label, 16) % 30 != 0]
    if set(p.label for p in calibration) & set(p.label for p in assessment):
        raise ValueError("calibration overlaps assessment")
    print("training", len(train), len(calibration), len(assessment), flush=True)
    unique_train = unique(train)
    tree, tree_stats = trees.fit(unique_train)
    print("layouts", tree_stats, flush=True)
    aligned, aligned_stats = alignment.fit(unique_train)
    print("alignments", aligned_stats, flush=True)
    ensemble = dict(tree=tree, alignment=aligned)
    samples = groups("calibration", calibration)
    pred = compare(samples, predictions(ensemble, [q for _, q in samples]))
    gates = {k: screen(v) for k, v in pred.items()}
    ensemble["gates"] = gates
    validation = {k: metrics(samples, items, gates[k]) for k, items in pred.items()}
    print("gates", gates, validation, flush=True)
    result = evaluate(ensemble, assessment)
    print("evaluation", result["original"], result["renamed"], flush=True)
    info = dict(
        scope="Structural match within the original demonstration stream. Separate groups by normalized program hash. No execution, reference challenge loading, or hidden test feedback.",
        training=stamp(train),
        calibration=stamp(calibration),
        assessment=stamp(assessment),
        train_programs=len(train),
        distinct_training_structures=len(unique_train),
        calibration_programs=len(calibration),
        assessment_programs=len(assessment),
        tree=tree_stats,
        alignment=aligned_stats,
        gates=gates,
        validation=validation,
        evaluation=result,
        files=sources,
    )
    if sources != manifest():
        raise RuntimeError("training changed")
    tmp = MODEL.with_suffix(".pending")
    torch.save(dict(info=info, tree=asdict(tree), alignment=aligned), tmp)
    tmp.replace(MODEL)
    commit(SUMMARY, dict(info, checkpoint=digest(MODEL)))
    print("checkpoint", digest(MODEL), flush=True)


def load():
    model = torch.load(MODEL, weights_only=True, map_location="cpu")
    info = model["info"]
    if info["files"] != manifest():
        raise ValueError("training manifest has changed")
    return dict(
        tree=trees.Grammar(**model["tree"]), alignment=model["alignment"], gates=info["gates"]
    ), info


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train()
