"""Separate locked generation and original offline judging for the additive projection."""

import json
import time
from random import Random

import torch

from .concept_train import ROOT
from .construct_blend import load_blend
from .construct_eval import judge, save, summary
from .continual import digest
from .program_provenance import fingerprint


def report(name):
    return json.loads((ROOT / "results" / ("construct_" + name + ".json")).read_text(encoding="utf8"))


def evaluate():
    from .code_challenge import TASKS, prompt
    from .paired_programs import examples
    from .paired_verify import fingerprint as corpus_hash
    from .unseen_challenge import TASKS as held

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    model, parent, projection = load_blend()
    challenge = [prompt(q) for q in list(TASKS) + list(held)]
    pairs = list(examples())
    reference = json.loads((ROOT / "results/paired_corpus.json").read_text(encoding="utf8"))
    if reference["sha256"] != corpus_hash(pairs) or reference["failures"]:
        raise ValueError("changed pair corpus")
    rng = Random(4312)
    reserved = [(row, rng.randrange(len(row.questions))) for row in pairs if row.heldout]
    statements = challenge + [row.questions[pick] for row, pick in reserved]
    meta = dict(parent=parent["sha256"], sha256=projection["sha256"], base=parent["parent"],
                training_manifest=parent["stream"], width=model.width, greedy_branch=True,
                challenge_seed=1729, pair_seed=4312, paired_hash=reference["sha256"],
                files={p: digest(ROOT / p) for p in ("construct_blend.py", "construct_projection.py",
                       "construct_decode.py", "construct_eval.py", "construct_assess.py",
                       "construct_flow.py", "wasm_judge.py")})
    outputs = []
    for i in range(0, len(statements), 4):
        batch = statements[i:i + 4]
        for q, (answer, eos, diag) in zip(batch, model.generate(batch), strict=True):
            outputs.append(dict(question_sha256=fingerprint(q), answer=answer, eos=eos, diag=diag))
        print("generated", len(outputs), round(time.monotonic() - started, 1), flush=True)
    source = save("blend_sealed", dict(**meta, submissions=outputs))
    # Prior outcomes and reference cases are not opened before all statements have been decoded.
    from .code_oracles import examples as original_examples
    from .program_provenance import known
    from .unseen_challenge import examples as new_examples
    seen = {src for _, src, _ in known("n1_duplex")}
    if any(row.source in seen for row, _ in reserved):
        raise ValueError("reserved program in training")
    suite = [(q, prompt(q), list(generator(i, seed=1729)), dict(group=group, index=i))
             for group, tasks, generator in (("original", TASKS, original_examples), ("held_out", held, new_examples))
             for i, q in enumerate(tasks)]
    suite.extend((row.questions[pick], row.questions[pick], row.cases,
                  dict(group="pairs", selected=pick, index=i, family=row.family))
                 for i, (row, pick) in enumerate(reserved))
    old = report("challenge")["cases"] + report("pairs")["cases"]
    if any(prev["question_sha256"] != now["question_sha256"]
           for prev, now in zip(old, outputs, strict=True)):
        raise RuntimeError("comparison prompts changed")
    judge(outputs, meta, suite, source)
    meta["summary"] = {}
    for label, subset in (("challenge", meta["cases"][:len(challenge)]), ("pairs", meta["cases"][len(challenge):])):
        stats = summary(subset)
        stats["changed_by_projection"] = sum(row["diag"].get("changed_by_projection", False) for row in subset)
        stats["changed_from_construct"] = sum(row["diag"].get("changed_from_construct", False) for row in subset)
        meta["summary"][label] = stats
    meta["independent_upper_bound"] = meta["summary"]["challenge"]["unmatched_passes"] / len(challenge)
    meta["elapsed"] = round(time.monotonic() - started, 1)
    save("blend", meta)
    print(meta["summary"], flush=True)


if __name__ == "__main__":
    evaluate()
