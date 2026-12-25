"""Post-hoc analysis only. Neither examples nor verdicts enter generation."""

import argparse
import ast
from collections import Counter

import torch

from . import program_actions_run as evaluation
from . import program_binder_run as base
from .continual import digest
from .program_binder import pad, vector
from .program_binder_fit import RESULTS, ROOT
from .program_shape_challenge import artifacts, verify
from .program_shape_fit import path
from .program_shape_labels import ARGUMENTS, FIELDS, TYPES, type_bits
from .program_shape_run import writer
from .typed_actions import signature_examples


def predicted(logits, prefix):
    def choose(name):
        return float(logits[FIELDS.index(f"{prefix}.{name}")])

    return max(TYPES[:3], key=choose)


def coarse(shape):
    for kind, bit in zip(TYPES[:3], type_bits(shape)[:3], strict=True):
        if bit == 1:
            return kind
    return None


def contradictions(answer, argtypes):
    """Count only definite contradictions on direct, never rebound formals.
    The check is deliberately partial. A dead branch can still be flagged.
    """
    module = ast.parse(answer)
    fn = next((f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == "solve"), None)
    if fn is None:
        return None, set()
    changed = {v.id for v in ast.walk(fn) if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)}
    params = {p.arg: coarse(k) for p, k in zip(fn.args.args, argtypes) if p.arg not in changed}

    def identify(v):
        return params.get(v.id) if isinstance(v, ast.Name) else None

    issues = set()
    for node in ast.walk(fn):
        if isinstance(node, (ast.For, ast.comprehension)) and identify(node.iter) == "number":
            issues.add("iterate_number")
        if isinstance(node, ast.Subscript) and identify(node.value) == "number":
            issues.add("index_number")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if (
                node.func.id in {"len", "enumerate", "sorted", "iter", "sum", "reversed"}
                and node.args
                and identify(node.args[0]) == "number"
            ):
                issues.add("collection_call_on_number")
            if node.func.id == "range" and any(identify(a) in ("text", "sequence") for a in node.args):
                issues.add("range_on_collection")
        if isinstance(node, ast.Compare):
            pairs = (node.left, *node.comparators)
            for lhs, op, rhs in zip(pairs, node.ops, pairs[1:]):
                if (
                    isinstance(op, (ast.Gt, ast.GtE, ast.Lt, ast.LtE))
                    and identify(lhs) is not None
                    and identify(lhs) == identify(rhs)
                    and ast.dump(lhs) == ast.dump(rhs)
                ):
                    issues.add("ordered_self_comparison")
    return len(fn.args.args), issues


@torch.inference_mode()
def diagnose(tag):
    from .program_binder_fit import teaching

    train, info, _ = teaching()
    tasks = evaluation.groups()
    prompts = [q for q, _ in tasks["challenge"]]
    stamp, frozen = verify(tag, prompts, info)
    _, _, details, report = artifacts(tag)
    recorded = base.load(report)
    base.check(digest(details) == recorded["details"] and recorded["seal"] == stamp, "changed records")
    net = writer(tag)
    x = pad([vector(q, net.vocab) for q in prompts])
    logits = net.net.shape.read(x[:, :, 0])
    # Only now inspect types of the previously scored input/output examples.
    verdicts = base.load(details)
    problems = evaluation.suite("challenge", tasks, {s for _, s, _ in train})
    base.check(
        evaluation.hashed(problems) == verdicts["vectors"] == recorded["vectors"], "changed cases"
    )
    stats = Counter()
    warnings = Counter()
    for log, pred, verdict, problem in zip(
        logits, frozen["answers"], verdicts["rows"], problems, strict=True
    ):
        base.check(pred["answer"] == verdict["answer"], "unsealed answer")
        args, result = signature_examples(problem[2])
        expected = len(args)
        read = int(log[: ARGUMENTS + 2].argmax())
        written, issues = contradictions(pred["answer"], args)
        bits = [(predicted(log, f"arg{j}"), coarse(t)) for j, t in enumerate(args)]
        good = read == expected and all(y == z and z is not None for y, z in bits)
        stats["questions"] += 1
        stats["read_arity_correct"] += int(read == expected)
        stats["emitted_arity_correct"] += int(written == expected)
        stats["reader_arity_lost"] += int(read == expected and written != expected)
        stats["argument_positions"] += expected
        stats["known_coarse_types"] += sum(z is not None for _, z in bits)
        stats["read_correct_types"] += sum(y == z for y, z in bits)
        stats["read_complete_coarse_input"] += int(good)
        stats["read_correct_output_type"] += int(predicted(log, "result") == coarse(result))
        stats["flagged_programs"] += bool(issues)
        warnings.update(issues)
        if verdict["status"] == "runtime":
            stats["runtime"] += 1
            stats["runtime_despite_correct_coarse_input"] += int(good)
            stats["runtime_wrong_emitted_arity"] += int(written != expected)
            stats["runtime_with_flag"] += bool(issues)
    result = dict(
        source=digest(ROOT / "program_shape_diagnose.py"),
        seal=stamp,
        report=digest(report),
        stats=stats,
        warnings=warnings,
        scope="After scoring only. Three coarse categories (number, text, sequence), without element type, dimensions, domains or constraints. Direct syntactic warnings do not establish which instruction caused a runtime error.",
    )
    out = path(tag, "_diagnostic.json", RESULTS)
    if out.exists():
        base.check(base.load(out) == result, "diagnostic drift")
    else:
        base.once(out, result)
    print(dict(stats), dict(warnings), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    torch.set_num_threads(1)
    diagnose(p.parse_args().tag)
