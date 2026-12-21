"""Counterfactual question probes after variable-address distillation.

These are positional code matches on the historical structural split. They
measure sensitivity, not functional correctness. The calibrated router is
assessed only on programs excluded from calibration. Nothing is executed.
"""

import json
import warnings
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_codec import pack, signature
from .induction_eval import commit
from .induction_mixture import load
from .induction_probe import rename
from .induction_train import corpus
from .program_provenance import fingerprint, structural


@torch.inference_mode()
def generate(stream, key, texts):
    rows = []
    for i in range(0, len(texts), 16):
        group = texts[i : i + 16]
        if key == "mixture":
            ids = stream.best(group)
        else:
            net, codec = (
                (stream.teacher, stream.old) if key == "teacher" else (stream.reader, stream.new)
            )
            ids = net.best(pack([codec.question(q) for q in group]))[0]
        for tokens in ids.tolist():
            rows.append(stream.old.text(tokens) if 2 in tokens else "")
    return rows


def stats(items, produced):
    correct = arity = matches = valid = 0
    for (row, _), code in zip(items, produced, strict=True):
        correct += int(code == row.form)
        entry = signature(code)
        valid += int(entry is not None)
        arity += int(entry is not None and entry[0] == row.argc)
        matches += int(entry is not None and structural(code) == structural(row.form))
    return dict(total=len(items), exact=correct, structural=matches, valid=valid, arity=arity)


def audit(stream, items, branches, control):
    questions = [q for _, q in items]
    changed = [rename(q, row.source, 3719 + i) for i, (row, q) in enumerate(items)]
    rng = Random(149213)
    other = []
    swapped = []
    for i, (row, q) in enumerate(items):
        candidates = [t for p, t in items if p.label != row.label and p.argc == row.argc]
        if candidates:
            swapped.append(i)
            other.append(rng.choice(candidates))
    out = dict(
        questions=len(questions),
        programs=len({row.label for row, _ in items}),
        renamed=sum(q != r for q, r in zip(questions, changed, strict=True)),
        canonical_input_unchanged=sum(
            stream.new.question(a) == stream.new.question(b)
            for a, b in zip(questions, changed, strict=True)
        ),
        versions={},
    )
    for name in branches:
        plain = generate(stream, name, questions)
        alias = generate(stream, name, changed)
        row = dict(
            original=stats(items, plain),
            aliases=stats(items, alias),
            identical=sum(a == b for a, b in zip(plain, alias, strict=True)),
            robust_exact=sum(a == b == p.form for (p, _), a, b in zip(items, plain, alias, strict=True)),
        )
        if control:
            mismatched = generate(stream, name, other)
            row["swapped"] = stats([items[i] for i in swapped], mismatched)
            row["changed_on_swap"] = sum(plain[j] != v for j, v in zip(swapped, mismatched, strict=True))
        out["versions"][name] = row
        print(name, row, flush=True)
    return out


def measure():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    stream, info = load()
    training, holdout = corpus()
    if (
        fingerprint(json.dumps([(p.source, p.statements) for p in training], ensure_ascii=False))
        != info["training"]
    ):
        raise ValueError("training corpus mismatch")
    items = [(row, t) for row in holdout for t in row.statements]
    Random(847149).shuffle(items)
    verification = [(row, q) for row, q in items if not int(row.label, 16) // 10 % 4]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        both = audit(stream, items, ("teacher", "transfer"), False)
        unseen = audit(stream, verification, ("teacher", "transfer", "mixture"), True)
    for name, stem in (("teacher", "writer"), ("transfer", "transfer")):
        meta = json.loads((ROOT / f"results/induction_{stem}.json").read_text(encoding="utf8"))
        if both["versions"][name]["original"]["exact"] != meta["log"][-1]["independent"]["exact"]:
            raise ValueError("unexpected exact match count")
    if unseen["programs"] != info["validation"]:
        raise ValueError("validation split mismatch")
    stats = dict(
        scope="Historical structural holdout only. Exact compares greedy positional code, not semantics or observed execution.",
        manifest=info["training"],
        teacher=info["teacher"],
        transfer=info["reader"],
        router=info["sha256"],
        source=digest(ROOT / "induction_counterfactual.py"),
        before_calibration=both,
        excluded_from_calibration=unseen,
    )
    commit(ROOT / "results/induction_counterfactual.json", stats)
    print("saved induction_counterfactual.json", flush=True)


if __name__ == "__main__":
    measure()
