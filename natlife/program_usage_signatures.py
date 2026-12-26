"""Derive abstract type targets from supplied, verified fit triples only.

This module never loads a split or runs a supplied program. The older
program_shape_fit.fit_signatures also constructs the full order corpus and
several mixed-split indexes. Use its signature representation here, but
recover those contracts directly from fit-side declarations and syntax.
"""

from __future__ import annotations

import ast
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from random import Random
from textwrap import dedent

from .program_actions import Invalid
from .program_binder import trace
from .program_reason_course import STREAMS
from .typed_actions import (
    ANY,
    INT,
    NULL,
    TEXT,
    Trace,
    signature_examples,
    signature_syntax,
)

SEED = 412
VECTOR = ("list", INT)
MATRIX = ("list", VECTOR)
PAIRS = ("list", ("tuple", INT, INT))
TRIPLES = ("list", ("tuple", INT, INT, INT))

# program_reason_course's primitive input declarations. No composition,
# question, or callable solution is generated to identify an input stream.
_STREAM_INPUT = dict(
    zip(
        (body for _, _, body in STREAMS),
        (
            VECTOR,
            VECTOR,
            VECTOR,
            VECTOR,
            VECTOR,
            VECTOR,
            MATRIX,
            PAIRS,
            TEXT,
            VECTOR,
            MATRIX,
            VECTOR,
            VECTOR,
            MATRIX,
        ),
        strict=True,
    )
)
_FIXED = {
    "elementary_paths": ((INT, TRIPLES, INT, INT, INT), INT),
    "elementary_resources": ((INT, TRIPLES, INT, INT, INT), INT),
    "seq_chain": ((VECTOR, VECTOR), INT),
    "seq_path": ((VECTOR, VECTOR, INT), INT),
    "seq_align": ((TEXT, TEXT, VECTOR), INT),
    "seq_embed": ((TEXT, TEXT, VECTOR), INT),
    "window_prefix": ((VECTOR, INT, INT, INT), INT),
    "window_spread": ((VECTOR, INT), INT),
    "structured_offline": ((VECTOR, TRIPLES), VECTOR),
}
_PAIRED = {
    "window": (VECTOR, INT),
    "subsequence": (VECTOR,),
    "previous": (VECTOR,),
    "tree": (VECTOR, VECTOR),
    "border": (VECTOR,),
    "distance": (INT, PAIRS, INT),
    "rank": (VECTOR,),
    "component": (VECTOR, PAIRS),
}


@dataclass(frozen=True)
class Entry:
    """One canonical AST. aliases counts distinct raw sources, including the first."""

    args: tuple
    result: tuple
    method: str
    aliases: int
    ambiguous: tuple[str, ...]

    @property
    def signature(self):
        return self.args, self.result


def _declaration(source, family, fn):
    """Read the contract for a supplied fit row without rendering any other row."""
    if family in _FIXED:
        return _FIXED[family]
    names = tuple(a.arg for a in fn.args.args)
    last = fn.body[-1]
    value = last.value if isinstance(last, ast.Return) else None
    if family in ("reason_course", "rephrase"):
        body, sep, _ = source.partition("\n    chosen = []\n")
        stream = _STREAM_INPUT.get(dedent(body.partition("\n")[2]))
        if sep and stream and names == ("xs", "k"):
            vector = isinstance(value, ast.Name) and value.id == "chosen"
            return (stream, INT), VECTOR if vector else INT
    if family == "ordered" and names:
        schedule = any(
            isinstance(n, ast.comprehension)
            and isinstance(n.iter, ast.Name)
            and n.iter.id == names[0]
            and isinstance(n.target, ast.Tuple)
            and len(n.target.elts) == 3
            for n in ast.walk(fn)
        )
        return (TRIPLES if schedule else VECTOR, *((INT,) * (len(names) - 1))), INT
    if family == "dag_reduction":
        inputs = {
            ("a", "k"): (VECTOR, INT),
            ("s", "k"): (TEXT, INT),
            ("n", "edges"): (INT, TRIPLES),
        }
        if names in inputs:
            pair = isinstance(value, ast.IfExp) and isinstance(value.body, ast.List)
            return inputs[names], VECTOR if pair else INT
    if family == "monotone_windows" and names in (("a",), ("a", "k")):
        return (VECTOR, INT)[: len(names)], INT
    if family in ("graph_route", "graph_tree"):
        args = (
            (VECTOR, TRIPLES, INT, INT)
            if family == "graph_route"
            else (VECTOR, PAIRS, INT)
        )
        vector = isinstance(value, ast.ListComp) or (
            isinstance(value, ast.Name) and value.id == "hit"
        )
        return args, VECTOR if vector else INT
    if family == "structured_merge":
        return (VECTOR,), VECTOR if isinstance(value, ast.List) else INT
    if family in ("structured_match", "window_pivot"):
        args = (TEXT, TEXT) if family == "structured_match" else (VECTOR, INT, INT)
        return args, VECTOR if "ans = []" in source else INT
    if family in _PAIRED:
        return _PAIRED[family], VECTOR if "ans.append(" in source else INT
    return None


def _lesson_examples(source, family):
    """Only exact source keys from fit are eligible for the independent witnesses."""
    if family.startswith("range_"):
        from . import range_lessons as course

        item = course._catalog().get(source)
        known = item is not None and item.family == family
    elif family.startswith("language_"):
        from . import language_lessons as course

        item = course._lessons.get(source)
        known = item is not None and "language_" + item[0] == family
    elif family.startswith("network_"):
        from . import network_lessons as course

        known = source in course._REFERENCES and any(
            lesson.source == source and lesson.family == family
            for lesson in course._LESSONS
        )
    elif family.startswith(("contest_", "technique_")):
        if family.startswith("contest_"):
            from . import contest_practice as course
        else:
            from . import technique_practice as course

        known = source in course._CASES and any(
            item[2] == source and item[0] == family for item in course._TASKS
        )
    else:
        return None
    if known:
        return signature_examples(course.examples(source, seed=SEED))
    return None


def _algorithm_signatures(groups):
    """Use only complete in-fit algorithm families, never the global catalog.

    The global catalog would also render an excluded family. Restrict the
    training-only factory to families present in full, verify exact membership
    before producing any arguments, and use its independent cases and oracle.
    """
    from .algorithm_lessons import _FAMILIES

    result = {}
    by_family = defaultdict(set)
    for source, families in groups.items():
        for family in families:
            if family in _FAMILIES and family != "interval_profit":
                by_family[family].add(source)
    flags = (False, True)
    specs = list(product(flags, flags, flags, range(3)))
    for family, allowed in by_family.items():
        if len(allowed) != len(specs):
            continue
        factory, cases, oracle = _FAMILIES[family]
        index = {factory(*spec)[1]: spec for spec in specs}
        if index.keys() != allowed:
            raise ValueError("algorithm teaching sources changed")
        for source, spec in index.items():
            rows = [(a, oracle(spec, *a)) for a in cases(spec, Random(SEED))]
            result[source, family] = signature_examples(rows)
    return result


def _unify(shapes):
    """Order-independent agreement. Missing evidence cannot undo a conflict."""
    known = {s for s in shapes if s not in (ANY, NULL)}
    if not known:
        return ANY, False
    if len(known) == 1:
        return next(iter(known)), False
    if len({(s[0], len(s)) for s in known}) != 1:
        return ANY, True
    kind, *parts = zip(*known, strict=True)
    children = [_unify(column) for column in parts]
    return (kind[0], *(s for s, _ in children)), any(bad for _, bad in children)


def _merge(observations, aliases):
    # Weak syntax is a fallback, never a vote against stronger evidence.
    reliable = [(sig, m) for sig, m in observations if m != "syntax"]
    used = reliable or observations
    methods = {m for _, m in used}
    method = next(iter(methods)) if len(methods) == 1 else "mixed"
    columns = zip(*((*args, result) for (args, result), _ in used), strict=True)
    fields = [_unify(col) for col in columns]
    args = tuple(s for s, _ in fields[:-1])
    conflicts = tuple(
        "result" if i == len(args) else f"arg{i}"
        for i, (_, conflict) in enumerate(fields)
        if conflict
    )
    return Entry(args, fields[-1][0], method, aliases, conflicts)


def _digest(items):
    """Stream the same SHA-256 as program_actions_run.hashed(list(items))."""
    h = sha256(b"[")
    for i, item in enumerate(items):
        if i:
            h.update(b", ")
        h.update(json.dumps(item, ensure_ascii=False).encode("utf8"))
    h.update(b"]")
    return h.hexdigest()


def build(train):
    """Return (canonical_source -> Entry, manifest) for fit triples in binder order.

    The caller supplies only training rows from program_reason_data.training or
    program_rephrase_course.training. No I/O values are retained in either output.
    """
    groups = defaultdict(set)
    count = 0

    def rows():
        nonlocal count
        for question, source, family in train:
            count += 1
            groups[source].add(family)
            yield question, source, family

    training = _digest(rows())
    algorithms = _algorithm_signatures(groups)
    evidence = defaultdict(list)
    aliases = Counter()
    skipped = 0
    for source, families in groups.items():
        try:
            canonical = trace(source)[0]
        except Invalid:
            skipped += 1
            continue
        aliases[canonical] += 1
        fn = ast.parse(source).body[0]
        observations = set()
        for family in sorted(families):
            sig = algorithms.get((source, family)) or _lesson_examples(source, family)
            method = "io"
            if sig is None:
                sig = _declaration(source, family, fn)
                method = "declared"
            if sig is not None:
                if len(sig[0]) != len(fn.args.args):
                    raise ValueError("incorrect teaching signature arity")
                observations.add((sig, method))
        if not observations:
            args, _ = signature_syntax(canonical)
            # Retain disagreements across returns until the final alias merge.
            outputs = Trace(canonical, args).outputs
            observations.update(
                ((args, result), "syntax") for result in outputs or [ANY]
            )
        evidence[canonical].extend(observations)
    entries = {s: _merge(values, aliases[s]) for s, values in evidence.items()}
    manifest = {
        "training": training,
        "rows": count,
        "sources": len(groups),
        "programs": len(entries),
        "skipped": skipped,
        "aliases": sum(aliases.values()) - len(entries),
        "ambiguous": sum(bool(v.ambiguous) for v in entries.values()),
        "methods": dict(Counter(v.method for v in entries.values())),
        "io_seed": SEED,
        "signatures": _digest(
            (s, e.args, e.result, e.method, e.aliases, e.ambiguous)
            for s, e in entries.items()
        ),
    }
    return entries, manifest
