"""Post-generation audit. Never expose a training answer or an evaluation case to generation."""

import argparse
import ast
import json
from collections import defaultdict
from hashlib import sha256

from .concept_train import ROOT
from .continual import digest


def fingerprint(source):
    return sha256(source.encode("utf8")).hexdigest()


def structural(source):
    """A conservative screen for alpha-renaming, whitespace and comments. No execution."""
    try:
        tree = ast.parse(source.strip())
    except (ValueError, SyntaxError, RecursionError):
        return None
    names = {}

    def name(s):
        return names.setdefault(s, "id" + str(len(names)))

    # Bind targets and formal parameters. Keep library calls and literals distinct.
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            name(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            name(node.id)
        elif isinstance(node, ast.FunctionDef):
            name(node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = names.get(node.id, node.id)
        elif isinstance(node, ast.arg):
            node.arg = names[node.arg]
        elif isinstance(node, ast.FunctionDef):
            node.name = names[node.name]
    return fingerprint(ast.dump(tree, include_attributes=False))


def known(name):
    if name in ("n1_phases", "n1_delta", "n1_variety", "n1_linked", "n1_duplex"):
        if name in ("n1_variety", "n1_linked", "n1_duplex"):
            from .variety_corpus import prepare as preparations
        else:
            from .phase_train import preparations
        replay, added, _, extra = (
            preparations(linked=True) if name in ("n1_linked", "n1_duplex") else preparations()
        )
        if name in ("n1_phases", "n1_variety", "n1_linked", "n1_duplex"):
            stats = json.loads((ROOT / f"results/train_{name}.json").read_text(encoding="utf8"))
            if name == "n1_duplex":
                writer = json.loads((ROOT / "results/train_n1_linked.json").read_text(encoding="utf8"))
                if (stats["parent"], stats["stream"]) != (writer["sha256"], writer["stream"]):
                    raise ValueError("reverse reader ancestry mismatch")
            from .program_model import lex

            for stream in (replay, extra):
                stream.sort(key=lambda row: len(lex(row[1])))
            actual = json.dumps(
                [replay, extra, [(r.questions, r.source, r.first, r.second) for r in added]],
                ensure_ascii=False,
            )
            if fingerprint(actual) != stats["stream"]:
                raise ValueError("training sample fingerprint differs")
        else:
            extra = []
            stats = json.loads((ROOT / "results/train_n1_delta.json").read_text(encoding="utf8"))
            replay_digest = fingerprint(json.dumps([(q, p) for q, p, f in replay], ensure_ascii=False))
            pair_digest = fingerprint(
                json.dumps([(r.questions, r.source) for r in added], ensure_ascii=False)
            )
            if (replay_digest, pair_digest) != (stats["replay_sha256"], stats["paired_hash"]):
                raise ValueError("unverified paired stream")
        yield from replay
        yield from extra
        for row in added:
            for text in row.questions:
                yield text, row.source, row.family
    else:
        raise ValueError("no verified training set for " + name)


class Provenance:
    def __init__(self, rows):
        self.exact = defaultdict(set)
        self.structure = defaultdict(set)
        self.prompts = set()
        self.count = 0
        for q, program, family in rows:
            self.count += 1
            self.prompts.add(fingerprint(q.strip()))
            source = program.strip()
            group = family if family != program else "basic"
            if fingerprint(source) not in self.exact:
                code = structural(source)
                if code is None:
                    raise ValueError("training program fails to parse")
                self.structure[code].add(group)
            self.exact[fingerprint(source)].add(group)

    def check(self, question, prompt, program):
        exact = self.exact.get(fingerprint(program.strip()), set())
        match = self.structure.get(structural(program), set())
        shared = any(fingerprint(text.strip()) in self.prompts for text in (question, prompt))
        return dict(
            exact=bool(exact),
            structure=bool(match),
            family=sorted(exact | match),
            same_question=shared,
            overlap=bool(exact or match or shared),
        )


def inspect(name):
    from .code_challenge import TASKS, prompt
    from .unseen_challenge import TASKS as held

    p = ROOT / "results" / f"program_{name}.json"
    raw = json.loads(p.read_text(encoding="utf8"))
    if digest(ROOT / "adapters" / (name + ".pt")) != raw["sha256"]:
        raise ValueError("wrong generation report")
    lookup = Provenance(known(name))
    data = dict(
        sha256=raw["sha256"],
        report=digest(p),
        statements=lookup.count,
        programs=len(lookup.exact),
        cases=[],
    )
    for suite, questions in (("original", TASKS), ("held_out", held)):
        for index, (q, row) in enumerate(zip(questions, raw[suite]["cases"], strict=True)):
            if (
                fingerprint(prompt(q)) != row["question_sha256"]
                or fingerprint(row["answer"]) != row["submission"]
            ):
                raise ValueError("wrong task or submission")
            item = lookup.check(q, prompt(q), row["answer"])
            item.update(suite=suite, index=index, passed=row["status"] == "small_cases_passed")
            data["cases"].append(item)
    data["passed"] = sum(x["passed"] for x in data["cases"])
    data["unmatched_passes"] = sum(x["passed"] and not x["overlap"] for x in data["cases"])
    data["independent_upper_bound"] = data["unmatched_passes"] / len(data["cases"])
    print(name, data["passed"], data["unmatched_passes"], [x for x in data["cases"] if x["passed"]])
    (ROOT / "results" / f"origin_{name}.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("n1_phases", "n1_delta", "n1_variety", "n1_linked", "n1_duplex"))
    inspect(**vars(p.parse_args()))
