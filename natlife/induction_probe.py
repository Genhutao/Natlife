"""Question interventions for the unseen portion of the historical training stream.

Use only the new writer for this analysis. All programs in this partition
were unseen by the writer during optimization. Only a smaller partition
was unseen by the separate reranker. Never run a generated program here.
"""

import json
import warnings
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .induction_codec import function, pack, signature
from .induction_interface import VARIABLE
from .induction_rank import interface, read_writer
from .induction_train import corpus
from .program_provenance import fingerprint, structural


def rename(text, source, seed):
    args = [a.arg for a in function(source).args.args]
    rng = Random(seed)
    mapping = {name: "field_" + str(i) + "_" + str(rng.randint(20, 999)) for i, name in enumerate(args)}
    return VARIABLE.sub(lambda m: mapping.get(m.group(), m.group()), text)


@torch.inference_mode()
def compare(writer, codec, pointer, texts, originals, arity):
    records = []
    for i in range(0, len(texts), 16):
        group = texts[i : i + 16]
        a, _, _ = pointer.infer(group)
        words, counts = writer.best(pack([codec.question(t) for t in group]))
        for j, (ids, count) in enumerate(zip(words.tolist(), counts.tolist(), strict=True)):
            guess = codec.text(ids)
            goal = originals[i + j]
            entry = signature(guess) if 2 in ids else None
            records.append(
                dict(
                    exact=guess == goal and 2 in ids,
                    structural=2 in ids and structural(guess) == structural(goal),
                    entry=entry is not None,
                    arity=entry is not None and entry[0] == arity[i + j],
                    predicted_arity=count + 1 == arity[i + j],
                    local_arity=int(a[j].argmax()) + 1 == arity[i + j],
                    code=fingerprint(guess),
                )
            )
    return records


def measure():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    writer, codec, meta = read_writer("writer")
    pointer, profile = interface(meta)
    past, held = corpus()
    assert not {p.label for p in past} & {p.label for p in held}
    if meta["training"] != fingerprint(
        json.dumps([(p.source, p.statements) for p in past], ensure_ascii=False)
    ):
        raise ValueError("mismatched corpus")
    rows = [(p, t) for p in held for t in p.statements]
    Random(847149).shuffle(rows)
    questions = [t for p, t in rows]
    aliases = [rename(t, p.source, i + 3719) for i, (p, t) in enumerate(rows)]
    goals = [p.form for p, t in rows]
    counts = [p.argc for p, t in rows]
    changed = [j for j, (a, b) in enumerate(zip(questions, aliases, strict=True)) if a != b]
    # Pair every item with a different program but the same arity.
    rng = Random(149213)
    mismatched = []
    control = []
    for p, text in rows:
        eligible = [t for other, t in rows if p.label != other.label and p.argc == other.argc]
        if eligible:
            control.append(len(mismatched))
        mismatched.append(rng.choice(eligible) if eligible else text)

    def summary(found, index):
        return dict(
            total=len(index),
            **{k: sum(int(found[i][k]) for i in index) for k in found[0] if k != "code"},
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        plain = compare(writer, codec, pointer, questions, goals, counts)
        reword = compare(writer, codec, pointer, aliases, goals, counts)
        shuffled = compare(writer, codec, pointer, mismatched, goals, counts)
    all_ids = list(range(len(rows)))
    result = dict(
        source=digest(ROOT / "induction_probe.py"),
        writer=meta["sha256"],
        interface=profile["sha256"],
        training=meta["training"],
        held_programs=len(held),
        scope="Diagnostic, no code execution or challenge feedback. Exact compares positional Python code, not semantic correctness. Swapped questions retain arity but change task.",
        baseline=summary(plain, all_ids),
        renamable_baseline=summary(plain, changed),
        renamed=summary(reword, changed),
        swapped=summary(shuffled, control),
        swappable_baseline=summary(plain, control),
        unchanged_after_rename=sum(plain[i]["code"] == reword[i]["code"] for i in changed),
        changed_after_swap=sum(plain[i]["code"] != shuffled[i]["code"] for i in control),
    )
    if meta["log"][-1]["independent"]["exact"] != result["baseline"]["exact"]:
        raise ValueError("cannot reproduce the exact evaluation")
    with (ROOT / "results/induction_probe.json").open("w", encoding="utf8") as out:
        json.dump(result, out, indent=2)
    print(result["baseline"], result["renamed"], result["swapped"], flush=True)


if __name__ == "__main__":
    measure()
