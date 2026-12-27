"""Disentangle event admission, scoped edits, recall and legacy verifications."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from unittest.mock import patch

import torch

from . import trace_context_repair_eval as repair
from .continual import digest
from .neural_dialogue import restore
from .occasion_link import load
from .occasion_verify_fit import signature
from .trace_context import TraceBank
from .trace_context_admission import NAME, PARENT
from .trace_context_admission_cases import changes, sessions, statements
from .trace_context_admission_fit import exclusions, inherited, materials
from .trace_context_admission_session import approved, attach, hear
from .trace_context_audit import ROOT, output, save
from .trace_context_dialogue import hear as previous
from .trace_context_open import evaluate, stories
from .trace_context_repair_transfer import cases, judge
from .trace_context_report import report
from .trace_context_revision_eval import fresh
from .trace_context_shared_cases import suite
from .trace_context_write_audit import mismatch, operands


def snapshot(reader, trained, *files):
    if not trained.startswith(NAME + "_") or not trained[len(NAME) + 1:].isalnum():
        raise ValueError("wrong model name")
    info = report(
        reader, "trace_context_admission_eval", "trace_context_admission_session",
        "trace_context_write_audit", "trace_context_open", "trace_context_repair_eval",
        "trace_context_repair_transfer", *files,
    )
    manifest = ROOT / "results" / ("train_" + trained + ".json")
    header = json.loads(manifest.read_text(encoding="utf8"))
    checksum = digest(ROOT / "adapters" / (trained + ".pt"))
    raw = restore(trained)["hashes"].numpy()
    words, reserved = exclusions()
    parent = inherited(reserved)
    if (
        header["sources"] != materials()
        or checksum != header["sha256"]
        or header["ledger"] != sha256(raw).hexdigest()
        or header["unique"] != len(raw)
        or header["excluded"] != len(reserved)
        or header["excluded_entities_sha256"] != sha256("\n".join(words).encode()).hexdigest()
        or any(row.tobytes() in reserved for row in raw)
    ):
        raise ValueError("changed reader or training overlap")
    info["checkpoints"][trained] = checksum
    info["checkpoints"][PARENT] = header["sources"]["parent"]
    info["admission"] = {
        "manifest": digest(manifest), "weights": trained, "new_ledger": len(raw),
        "parent_ledger": len(parent), "excluded_utterances": len(reserved),
        "excluded_terms": len(words), "current_overlap": 0, "parent_overlap": 0,
    }
    return info


def statements_test(net, callback, trials, ledger):
    totals, examples, first = defaultdict(Counter), [], set()
    day = 725771
    for case in trials:
        if signature(case.line) in ledger:
            raise ValueError("test passage in training")
        state, reply = callback(net, None, case.line, day, 1)
        wrote = bool(state and state.rows)
        facts = {c.field: net.decode(c) for c in state.rows[-1].cells} if wrote else {}
        required = operands(case.expected, day)
        diff = mismatch(required, facts)
        positive = bool(case.expected)
        correct = bool(not diff and wrote == positive)
        candidate = None
        if hasattr(net, "admission"):
            decision = net.admission.read(case.line)
            if decision.act == "record" and approved(decision):
                candidate = decision.frame
        groups = ["observations" if positive else "controls", case.kind]
        if case.line not in first:
            groups.append("distinct_observations" if positive else "distinct_controls")
            first.add(case.line)
        for kind in groups:
            totals[kind].update(
                n=1, passed=int(correct), writes=int(wrote), bad_write=int(wrote and not correct),
            )
            if hasattr(net, "admission"):
                totals[kind].update(
                    proposed=int(bool(candidate)),
                    correct_proposal=int(operands(candidate, day) == required),
                )
        if not correct:
            examples.append({
                "kind": case.kind, "input": case.line, "required": required,
                "actual": facts, "mistakes": diff, "message": reply.text if reply else "",
            })
    return {"counts": totals, "failures": examples}


def dialogue_test(net, callback, probes, ledger):
    totals, details, misses = Counter(), defaultdict(Counter), []
    for n, (name, rows) in enumerate(probes):
        actual = evaluate(n, name, rows, net, callback, ledger)
        if any(line["seen_by_new_head"] for line in actual):
            raise ValueError("training overlap in dialogue evaluation")
        for counter in (totals, details[name.split("_")[0]]):
            counter.update(sessions=1, complete=int(all(item["ok"] for item in actual)))
            for row in actual:
                query = row["query"]
                answerable = row["expected"]["event"] == "answer"
                counter.update(
                    turns=1, passed=int(row["ok"]), queries=int(query),
                    passed_queries=int(query and row["ok"]), wrote_on_query=int(query and row["changed"]),
                    requested_answers=int(answerable), exact_answers=int(answerable and row["ok"]),
                    wrong_answer=int(row["wrong_answer"]), admitted=int(not query and row["ok"]),
                )
        misses.extend(row for row in actual if not row["ok"])
    return {"counts": totals, "groups": details, "failures": misses}


def concise(result):
    return {"counts": result["counts"], "failures": [x for x in result["rows"] if not x["ok"]]}


@torch.inference_mode()
def run(tag, reader, trained):
    result = output(tag)
    initial = snapshot(reader, trained)
    shared = load(capacity=72, verify=True)
    old = TraceBank.from_bank(shared, reader=reader)
    new = attach(TraceBank.from_bank(shared, reader=reader), trained)
    ledger = {row.tobytes() for row in restore(trained)["hashes"].numpy()}
    arms = {}
    for label, model, apply in (("previous", old, previous), ("admission", new, hear)):
        arm = arms[label] = {}
        for title, stream in (("open", stories()), ("sessions", sessions())):
            arm[title] = dialogue_test(model, apply, stream, ledger)
            print(label, title, arm[title]["counts"], flush=True)
        for title, stream in (("old_statements", suite()), ("statements", statements())):
            arm[title] = statements_test(model, apply, stream, ledger)
            stats = arm[title]["counts"]
            print(label, title, stats["observations"], stats["controls"], flush=True)
        arm["original_edits"] = concise(repair.isolated(model, apply))
        for title, tests in (("transfer", cases()), ("nested", fresh()), ("edits", changes())):
            arm[title] = concise(judge(model, apply, tuple(tests), ledger))
            if any(c["seen"] for c in arm[title]["counts"].values()):
                raise ValueError("training overlap in amendment")
        for title in ("original_edits", "transfer", "nested", "edits"):
            stats = arm[title]["counts"]
            print(label, title, stats["edit"], "negative writes",
                  sum(row["writes"] for key, row in stats.items() if key != "edit"), flush=True)
    with patch.object(repair, "amended_hear", hear):
        regression = repair.regress(old, new)
    print("legacy differences", len(regression["changes"]), flush=True)
    if initial != snapshot(reader, trained):
        raise ValueError("changed evaluation sources or weights")
    save(result, {
        "provenance": initial, "arms": arms, "regression": regression,
        "scope": (
            "Synthetic, developer-authored tests of an optional numeric diary. Current new worlds and edits "
            "were authored before this training round. Earlier suites are post-hoc. No independent blind "
            "validation or general dialogue claim. Assessment requires exact stored operands on isolated "
            "statements. Dialogue admissions use the prior public status rubric. Recall requires field, "
            "value, habit indicator and exact witness set. Paired histories can reuse a surface form. "
            "No private archive, remote teacher, production web dispatch or GPU inference was tested."
        ),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--reader", required=True)
    parser.add_argument("--trained", required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
