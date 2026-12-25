"""Fit-only small-sample probe. Static comparisons, never execute generated code."""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter, defaultdict
from random import Random

import torch

from .program_actions import Invalid
from .program_binder import Frames, context_ids, pad, trace, vector
from .program_binder_fit import peak_mb, teaching
from .program_contract_run import VARIANTS
from .program_contract_run import writer as trained_writer
from .program_contract_state import KINDS
from .program_shape_labels import FIELDS, TYPES
from .program_shape_run import writer as parent_writer
from .typed_actions import signature_examples
from .typed_actions_course import distort, family_examples


def sample(rows, per_family=3):
    sections = defaultdict(dict)
    for q, s, family in rows:
        if family != "ordered":
            sections[family].setdefault(s, q)
    rng = Random(312109)
    chosen = []
    for family in sorted(sections):
        options = list(sections[family])
        rng.shuffle(options)
        for s in options[:per_family]:
            chosen.append((sections[family][s], s, family))
    signatures = {s: signature_examples(list(w)) for s, w in family_examples(chosen)}
    result = []
    for q, s, _ in chosen:
        if s not in signatures:
            continue
        try:
            _, events, states = trace(s)
        except Invalid:
            continue
        result.append((q, events, states, signatures[s]))
    return result


def matrix(states, events, writer):
    last = 1
    rows, targets = [], []
    for state, (_, _, action) in zip(states, events, strict=True):
        rows.append(context_ids(state, last, writer.tags, writer.actions))
        last = writer.actions[action]
        targets.append(last)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(targets, dtype=torch.long)


def legal_choices(scores, events, writer):
    # Replay the reference prefix, not the selected actions. Legality is the
    # same lexical predicate Writer uses during a free derivation.
    selected = []

    def policy(slot, tag, allowed):
        i = len(selected)
        assert events[i][:2] == (slot, tag)
        choices = writer.slots[slot]
        top = next(
            j
            for j in scores[i].argsort(descending=True).tolist()
            if j in choices and allowed(writer.symbols[j])
        )
        selected.append(top)
        return events[i][2]

    Frames(policy).start()
    return torch.tensor(selected)


def distance(left, right):
    """Count actual insertions, deletions and replacements after a free rollout."""
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        nxt = [i]
        for j, b in enumerate(right, 1):
            nxt.append(min(row[j] + 1, nxt[-1] + 1, row[j - 1] + int(a != b)))
        row = nxt
    return row[-1]


@torch.inference_mode()
def compare(writer, examples, rewrite):
    metrics = Counter()
    for start in range(0, len(examples), 12):
        batch = examples[start : start + 12]
        questions = [distort(q) if rewrite else q for q, *_ in batch]
        tensors = [matrix(states, events, writer) for _, events, states, _ in batch]
        states = pad([x for x, _ in tensors])
        prompts = pad([vector(q, writer.vocab) for q in questions])
        branch = getattr(writer.net, "use_contract", False)
        if branch:
            reader, typed = writer.net.controller.reader(prompts[:, :, 0])
            typed = typed.reshape(len(batch), -1, len(KINDS)).softmax(-1)
        else:
            reader = writer.net.shape.read(prompts[:, :, 0])
        action_scores, _ = writer.net(writer.net.encode(prompts), states)
        outcomes = writer.generate(questions)
        for i, ((q, events, _, (types, _)), (_, y), out) in enumerate(
            zip(batch, tensors, outcomes, strict=True)
        ):
            legal = legal_choices(action_scores[i], events, writer)
            count = len(types)
            read = reader[i, :8].argmax().item()
            predicted = writer.symbols[int(legal[0])][1]
            metrics["questions"] += 1
            metrics["read_arity"] += read == count
            metrics["chosen_arity"] += predicted == count
            metrics["emitted_arity"] += (
                bool(out["answer"])
                and len(ast.parse(out["answer"]).body[0].args.args) == count
            )
            metrics["read_but_lost"] += read == count and predicted != count
            for j, shape in enumerate(types):
                target = {"num": 0, "text": 1, "list": 2, "tuple": 2}.get(shape[0])
                if target is None or j >= 6:
                    continue
                indices = [FIELDS.index(f"arg{j}.{k}") for k in TYPES[:3]]
                metrics["coarse_known"] += 1
                if branch:
                    scores = torch.stack(
                        (typed[i, j, 0], typed[i, j, 1], typed[i, j, 2:5].sum())
                    )
                else:
                    scores = reader[i, indices]
                metrics["coarse_correct"] += int(scores.argmax()) == target
                metrics["class_" + shape[0]] += 1
            metrics["teacher_positions"] += len(y)
            metrics["teacher_correct"] += int(legal.eq(y).sum())
            metrics["teacher_exact"] += bool(legal.eq(y).all())
            for pos, (_, _, act) in enumerate(events):
                if act[0] in ("load", "new", "write"):
                    metrics["bindings"] += 1
                    metrics["binding_correct"] += int(legal[pos] == y[pos])
            first = torch.nonzero(legal.ne(y)).flatten()
            if first.numel():
                metrics["first_" + events[int(first[0])][0]] += 1
            actual = []
            if out["answer"]:
                try:
                    actual = trace(out["answer"])[1]
                except Invalid:
                    actual = []
                metrics["free_exact"] += actual == events
                metrics["complete"] += 1
            metrics["free_action_edits"] += distance(
                [e[2] for e in events], [e[2] for e in actual]
            )
    return dict(metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--per-family", type=int, default=3)
    cli.add_argument("--tag")
    cli.add_argument("--variant", choices=VARIANTS, default="contract")
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not 1 <= args.per_family <= 6:
        raise ValueError("small sample only")
    examples = sample(teaching()[0], args.per_family)
    net = trained_writer(args.tag, args.variant) if args.tag else parent_writer("a")
    print(
        json.dumps(
            {
                "fit": compare(net, examples, False),
                "distorted_fit": compare(net, examples, True),
                "peak_mb": peak_mb(),
            },
            ensure_ascii=False,
        )
    )
