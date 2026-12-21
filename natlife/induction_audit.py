"""Audit sealed predictions against the frozen training manifests and judge.

Run only after evaluation. A second, stricter family screen erases literal
values as well as local names. Similar control flow is flagged for manual
review, not described as a new independent algorithm.
"""

import ast
import json
import warnings
from collections import Counter

from .concept_train import ROOT
from .construct_eval import clean
from .continual import digest
from .induction_codec import encode_arguments
from .induction_eval import LABELS, REPORT, SEALED, cases, commit, summarize, verify
from .program_provenance import Provenance, fingerprint, known, structural


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


class EraseValues(ast.NodeTransformer):
    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)


def family(program):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(program)
            result = ast.unparse(EraseValues().visit(tree))
            return structural(result)
        except (ValueError, SyntaxError, RecursionError, OverflowError):
            return None


def examine_cases(output, reference, questions, origins, controls):
    statistics = Counter()
    for record, entry, (q, prompt, tests, meta) in zip(output, reference, questions, strict=True):
        require(entry["question_sha256"] == fingerprint(prompt), "question changed")
        require(all(record[k] == v for k, v in entry.items()), "sealed prediction changed")
        require(record["submission"] == fingerprint(entry["answer"]), "judge submission changed")
        require(all(record[k] == v for k, v in meta.items()), "case membership changed")
        require(
            len(tests) == record["total"] and 0 <= record["passed"] <= len(tests), "wrong sample count"
        )
        require(
            (record["status"] == "small_cases_passed") == (record["passed"] == len(tests)),
            "wrong status",
        )
        require(origins.check(q, prompt, entry["answer"]) == record["origin"], "origin mismatch")
        require(clean(entry["answer"]) == record["static"], "static check mismatch")
        stats = entry["diag"]
        if stats["chosen"] != "unfiltered":
            require(entry["eos"] and record["static"] and stats["viable"] > 0, "invalid selection")
        if stats["chosen"] == "weave":
            require(stats["added"] > 0, "missing join")
        norm = encode_arguments(entry["answer"])
        if norm is not None:
            require(structural(norm) == structural(entry["answer"]), "renaming changed structure")
        form = family(entry["answer"])
        source = record["origin"]
        statistics["submissions"] += 1
        statistics["exact_training_match"] += int(source["exact"])
        statistics["structural_training_match"] += int(source["structure"])
        statistics["question_match"] += int(source["same_question"])
        statistics["same_shape_after_literal_erasure"] += int(form in controls)
        statistics["generated_using_join"] += int(stats["chosen"] == "weave")
        if record["status"] == "small_cases_passed":
            statistics["passed"] += 1
            statistics["passed_without_origin_match"] += int(not source["overlap"])
            statistics["passed_and_new_control_shape"] += int(
                not source["overlap"] and form not in controls
            )
            statistics["passed_join"] += int(stats["chosen"] == "weave")
    return dict(statistics)


def inspect():
    raw = json.loads(REPORT.read_text(encoding="utf8"))
    frozen = json.loads(SEALED.read_text(encoding="utf8"))
    require(raw["source"] == digest(SEALED), "answer archive changed")
    training = verify(frozen)
    suite = cases(training)
    base = ROOT / "results/construct_blend.json"
    require(raw["baseline"] == digest(base), "prior changed")
    comparison = json.loads(base.read_text(encoding="utf8"))
    origins = Provenance(known("n1_duplex"))
    controls = {family(s) for s in training}
    require(None not in controls, "could not normalize a training source")
    require(set(raw["branches"]) == set(frozen["submissions"]) == set(LABELS), "missing branch")
    report = dict(
        sealed=digest(SEALED),
        results=digest(REPORT),
        prior=digest(base),
        training_statements=origins.count,
        programs=len(training),
        control_shapes=len(controls),
        source=digest(ROOT / "induction_audit.py"),
        scope="The new-shape count is a conservative review flag. Correctness beyond the finite examples and complexity are unverified.",
        verified={},
    )
    for label in LABELS:
        rows = raw["branches"][label]
        require(rows["attempts"] == 1 and not rows["complexity_checked"], "judge contract differs")
        require(rows["source"] == raw["source"] and rows["pyodide"] == "0.27.7", "judge input differs")
        require(len(rows["cases"]) == len(frozen["submissions"][label]) == 68, "missing question")
        report["verified"][label] = {}
        for name, part in (("challenge", slice(0, 20)), ("pairs", slice(20, None))):
            subset = rows["cases"][part]
            check = examine_cases(
                subset, frozen["submissions"][label][part], suite[part], origins, controls
            )
            stats = summarize(subset, comparison["cases"][part])
            require(stats == rows["summary"][name], "aggregate changed")
            require(
                check.get("passed_without_origin_match", 0) == stats["unmatched_passes"],
                "screen mismatch",
            )
            if name == "challenge":
                require(
                    stats["samples"] == 1373 and rows["upper_bound"] == stats["unmatched_passes"] / 20,
                    "changed challenge",
                )
            else:
                require(stats["samples"] == 576, "changed pair examples")
            report["verified"][label][name] = check
    commit(ROOT / "results/induction_audit.json", report)
    print(json.dumps(report["verified"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    inspect()
