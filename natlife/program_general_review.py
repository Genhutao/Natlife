"""Read-only diagnosis of frozen predictions. No new inference or execution."""

import json
from collections import Counter
from math import fsum

import torch

from .continual import digest
from .program_general_eval import AUTHOR, LABELS, SHARED, questions, vectors
from .program_general_fit import MODEL, setup
from .program_general_run import REPORT, SEAL, STORE, check, load, stamped
from .program_provenance import fingerprint
from .program_semantic import ngrams


def evidence(reader, text):
    """Add each distinct known n-gram's DAG minus nonnegative-graph vote."""
    table = reader["reader"]["pool.weight"]
    words = reader["words"]
    return {term: float(table[words[term], 1]) - float(table[words[term], 0])
            for term in sorted(ngrams(text) & words.keys())}


def graph_report(reader, texts, entries):
    shared = evidence(reader, SHARED)
    positive = fsum(v for v in shared.values() if v > 0)
    negative = fsum(v for v in shared.values() if v < 0)
    margins = [fsum(evidence(reader, q).values()) for q in texts]
    check([int(d > 0) for d in margins] == [row["fields"][0] for row in entries],
          "weight sums do not explain the frozen graph decisions")
    terms = [(term, round(v, 4)) for term, v in sorted(shared.items(), key=lambda p: p[1]) if v]
    out = dict(common_positive=round(positive, 4), common_negative=round(negative, 4),
               common_total=round(positive + negative, 4), lowest=terms[:5], highest=terms[-5:])
    for name, part in (("other_author", margins[:len(AUTHOR)]), ("recombined", margins[len(AUTHOR):])):
        out[name] = dict(low=round(min(part), 4), high=round(max(part), 4),
                         predicted_dag=sum(x > 0 for x in part))
    return out


def check_counterexample(row, tests):
    """Independently verify the logged first failure for integer-valued tasks."""
    check(row["total"] == len(tests) and 0 <= row["passed"] <= len(tests), "invalid case count")
    if row["status"] not in ("wrong", "runtime"):
        check("counterexample" not in row, "unexplained failure")
        return
    case = row["counterexample"]
    expected, observed = case["expected"], case["observed"]
    check((case["inputs"], expected) in tests and type(expected) is int, "unknown case")
    check(row["passed"] < len(tests), "missing failed case")
    if row["status"] == "runtime":
        check(bool(observed.get("error")), "missing error")
    else:
        check("value" in observed and (type(observed["value"]) is not int or observed["value"] != expected),
              "counterexample matches reference")


def review():
    report, sealed = load(REPORT), load(SEAL)
    answers, texts = sealed["answers"], questions()
    check(digest(SEAL) == report["seal"] and digest(MODEL) == report["manifest"]["model"]
          and sealed["manifest"] == report["manifest"] and stamped(answers) == report["submissions"]
          and stamped(texts) == report["manifest"]["texts"]
          and stamped(LABELS) == report["manifest"]["protocol"], "wrong review inputs")
    suite = vectors()
    check(stamped(suite) == report["vectors"], "vector drift")
    judgments = {}
    for name, expected in report["judgments"].items():
        check(name.startswith("program_general_judged_v2_") and name.endswith(".json")
              and name[len("program_general_judged_v2_"):-5].isdigit(), "unexpected record")
        path = STORE / name
        check(digest(path) == expected, "batch drift")
        part = load(path)
        check(part["seal"] == report["seal"] and part["suite"] == report["vectors"], "wrong receipt")
        for row in part["rows"]:
            i = row["index"]
            key = i, row["submission"]
            check(key not in judgments and fingerprint(row["answer"]) == key[1]
                  and row["question_sha256"] == fingerprint(texts[i]), "misbound verdict")
            check_counterexample(row, suite[i])
            judgments[key] = row
    jobs = {(i, fingerprint(row["answer"])) for rows in answers.values() for i, row in enumerate(rows)}
    check(judgments.keys() == jobs and len(jobs) == report["distinct_jobs"], "judgment coverage")
    result = dict(report_sha256=digest(REPORT), unique_status=dict(Counter(
        row["status"] for row in judgments.values())))
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    result["graph"] = {k: graph_report(checkpoint[k], texts, answers[k]) for k in ("local", "whole")}
    for group, span in (("other_author", range(len(AUTHOR))), ("recombined", range(len(AUTHOR), len(texts)))):
        result[group] = {}
        for branch, entries in answers.items():
            rows = [judgments[i, fingerprint(entries[i]["answer"])] for i in span]
            stats = report["groups"][group][branch]
            check(stats["passed"] == sum(r["passed"] == r["total"] for r in rows)
                  and stats["matched"] == sum(r["passed"] for r in rows)
                  and stats["cases"] == sum(r["total"] for r in rows)
                  and stats["overlap"] == sum(r["origin"]["overlap"] for r in rows)
                  and stats["status"] == dict(Counter(r["status"] for r in rows)), "incorrect totals")
            result[group][branch] = dict(
                same_source_as_local=sum(entries[i]["answer"] == answers["local"][i]["answer"] for i in span),
                only_graph_wrong=sum(entries[i]["fields"][0] != LABELS[i][0] and
                                     tuple(entries[i]["fields"][1:]) == LABELS[i][1:] for i in span),
            )
    return result


if __name__ == "__main__":
    setup()
    print(json.dumps(review(), ensure_ascii=False, indent=2))
