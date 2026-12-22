"""Post-seal, training-vocabulary-only diagnostic. No task prompts or answers."""

import json
import symtable

import torch

from .construct_structure import BUILTINS
from .continual import digest
from .induction_eval import commit
from .transfer_code import dependencies as sealed_dependencies
from .transfer_code_run import MODEL, ROOT, SEAL

REPORT = ROOT / "results/transfer_code_scope.json"


def dependencies(text):
    """Use function scope to keep inlined comprehension targets local in Python 3.12."""
    source = "def _expression():\n    return (" + text + ")"
    todo = symtable.symtable(source, "<scope>", "exec").get_children()
    names = set()
    while todo:
        scope = todo.pop()
        todo.extend(scope.get_children())
        names.update(
            symbol.get_name()
            for symbol in scope.get_symbols()
            if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in BUILTINS
        )
    return frozenset(names)


def eligible(options, local, reads):
    # The learned site table has no dynamic argument list or enclosing loops.
    # Compare only dependencies that are neither arguments nor loop-role markers.
    allowed = set().union(*(reads(v) for v in local))
    return {
        v
        for v in options
        if all(x in allowed or x.startswith(("_arg", "_loop_role_")) for x in reads(v))
    }


def audit(heads):
    lexicon = {v for head in heads["weights"] for v in head}
    result = dict(
        distinct_expressions=len(lexicon),
        changed_read_sets=sum(sealed_dependencies(v) != dependencies(v) for v in lexicon),
        site_options_added=0,
        site_options_removed=0,
    )
    for idx, local in heads["sites"].values():
        options = heads["weights"][idx]
        before = eligible(options, local, sealed_dependencies)
        after = eligible(options, local, dependencies)
        result["site_options_added"] += len(after - before)
        result["site_options_removed"] += len(before - after)
    return result


def main():
    torch.set_num_threads(1)
    stamp = digest(MODEL)
    if not SEAL.is_file():
        raise ValueError("run only after sealing")
    saved = torch.load(MODEL, weights_only=True, map_location="cpu")
    result = audit(saved["model"]["heads"])
    report = dict(
        scope="Training vocabulary only. No decoding, test data, or verdict changes.",
        checkpoint=stamp,
        source=digest(ROOT / "transfer_code_scope.py"),
        **result,
    )
    if REPORT.exists() and report != json.loads(REPORT.read_text(encoding="utf8")):
        raise ValueError("scope audit changed")
    print(result)
    commit(REPORT, report)


if __name__ == "__main__":
    main()
