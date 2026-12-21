"""Independently verify sealed submissions, source manifests and paired changes."""

import json
from collections import Counter

from .concept_train import ROOT
from .construct_eval import clean, save, summary
from .continual import digest
from .program_provenance import Provenance, fingerprint, known


def data(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def compare(a, b):
    changed = won = lost = 0
    for first, last in zip(a, b, strict=True):
        require(first["question_sha256"] == last["question_sha256"], "question changed")
        require(first["total"] == last["total"], "different sample count")
        changed += first["submission"] != last["submission"]
        old = first["status"] == "small_cases_passed"
        new = last["status"] == "small_cases_passed"
        won += int(not old and new)
        lost += int(old and not new)
    return dict(changed=changed, gained=won, lost=lost,
                samples=sum(y["passed"] - x["passed"] for x, y in zip(a, b, strict=True)))


def inspect():
    from .code_challenge import TASKS, prompt
    from .paired_programs import examples
    from .unseen_challenge import TASKS as reserved
    from random import Random

    seed = Random(4312)
    challenge = [(text, prompt(text)) for text in list(TASKS) + list(reserved)]
    pairs = [(q, q) for item in examples() if item.heldout for q in [seed.choice(item.questions)]]
    require(len(challenge) == 20 and len(pairs) == 48, "suite dimensions")
    provenance = Provenance(known("n1_duplex"))
    materials = {}
    for name, ck in (("train_n1_duplex", "n1_duplex"), ("construct_train", "construct_n1"),
                     ("construct_projection", "construct_projection")):
        meta = data(name)
        actual = digest(ROOT / "adapters" / (ck + ".pt"))
        require(actual == meta["sha256"], "mismatched weights")
        materials[ck] = actual
        for path, expected in meta.get("files", {}).items():
            require(digest(ROOT / path) == expected, "mismatched training source")
    require(data("construct_train")["parent"] == materials["n1_duplex"], "writer ancestry")
    require(data("construct_projection")["parent"] == materials["construct_n1"], "projection ancestry")
    require(data("construct_projection")["file"] == digest(ROOT / "construct_projection.py"), "fit source")
    runs, checked = {}, {}
    for name, rows, ck in (("challenge", challenge, "construct_n1"), ("pairs", pairs, "construct_n1"),
                           ("pairs_duplex", pairs, "n1_duplex"),
                           ("blend", challenge + pairs, "construct_projection")):
        title = "construct_" + name
        raw, sealed = data(title), data(title + "_sealed")
        require(digest(ROOT / "results" / (title + "_sealed.json")) == raw["source"], "modified seal")
        require(raw["sha256"] == materials[ck], "wrong model")
        require(raw["attempts"] == 1 and raw["pyodide"] == "0.27.7", "changed protocol")
        require(all(raw[k] == v for k, v in sealed.items() if k != "submissions"), "changed metadata")
        for path, expected in raw.get("files", raw.get("code", {})).items():
            require(digest(ROOT / path) == expected, "changed decoder source")
        for (question, text), before, after in zip(rows, sealed["submissions"], raw["cases"], strict=True):
            require(all(after[k] == v for k, v in before.items()), "submission changed")
            require(after["question_sha256"] == fingerprint(text), "wrong question")
            require(after["submission"] == fingerprint(after["answer"]), "wrong answer hash")
            require(after["origin"] == provenance.check(question, text, after["answer"]), "overlap drift")
            require(after["static"] == clean(after["answer"]), "diagnostic drift")
        checked[name] = dict(sealed=raw["source"], result=digest(ROOT / "results" / (title + ".json")))
        runs[name] = raw["cases"]
    parent = data("program_n1_duplex")
    require(parent["sha256"] == materials["n1_duplex"], "wrong baseline")
    old = parent["original"]["cases"] + parent["held_out"]["cases"]
    for row, (question, text) in zip(old, challenge, strict=True):
        require(row["submission"] == fingerprint(row["answer"]), "baseline hash mismatch")
        row.update(static=clean(row["answer"]), origin=provenance.check(question, text, row["answer"]))
    out = dict(verified=checked, models=materials, training_statements=provenance.count,
               training_programs=len(provenance.exact), complexity_verified=False,
               note="Previously exercised suites. Exact and alpha-equivalent screening cannot certify semantic novelty.")
    for suite, baseline, first, second in (("challenge", old, runs["challenge"], runs["blend"][:20]),
                                           ("pairs", runs["pairs_duplex"], runs["pairs"], runs["blend"][20:])):
        out[suite] = dict(duplex=summary(baseline), construct=summary(first), projected=summary(second),
                          first_change=compare(baseline, first), second_change=compare(first, second),
                          combined_change=compare(baseline, second),
                          projected_runtime=Counter(x.get("counterexample", {}).get("observed", {}).get("error")
                                                    for x in second if x["status"] == "runtime"))
        print(suite, [(summary(row)["passed"], summary(row)["samples_passed"])
                      for row in (baseline, first, second)], out[suite]["combined_change"])
    save("audit", out)


if __name__ == "__main__":
    inspect()
