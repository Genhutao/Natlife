"""Fit-only signature, iteration, binding and first-divergence targets.

A shadow row is admitted only for the exact question and canonical program
supplied by the caller. The earlier draft is parsed as data, never executed.
Only numeric supervision is stored in the course. None is part of a writer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from types import SimpleNamespace

import torch
from torch.nn.utils.rnn import pad_sequence

from .program_actions import Invalid
from .program_actions_run import hashed
from .program_binder import pad, trace, vector
from .program_contract_labels import annotations
from .program_reason import ReasonWriter
from .program_reason_data import compile_course as original
from .program_repair import CUES
from .program_shape_labels import FIELDS, abstract
from .program_usage_signatures import build
from .typed_actions import ANY

_COLUMNS = tuple(FIELDS.index(key) for key in CUES)


def _compact_vocabulary(data):
    """Fix gaps left by singleton n-grams in tiny courses, including cached forms."""
    vocab = data["spec"]["vocab"]
    highest = max(vocab.values(), default=1)
    if highest < len(vocab) + 2:
        return  # The dense parent vocabulary and all of its tensors stay unchanged.
    dense = {token: i for i, token in enumerate(vocab, start=2)}
    remap = torch.arange(highest + 1, dtype=torch.int32)
    remap[list(vocab.values())] = torch.arange(2, len(vocab) + 2, dtype=torch.int32)
    for forms, *_ in data["rows"]:
        forms[:] = [remap[form.long()] for form in forms]
    data["spec"]["vocab"] = dense


def _aligned_events(raw, expected):
    for source in raw:
        try:
            canonical, events, _ = trace(source)
        except Invalid:
            continue
        if canonical == expected:
            return events
    raise ValueError("shadow question does not belong to this training program")


def _labels(source, entry, events):
    # Even a weak row has a definite arity and observable control structure.
    # Do not promote syntax-only guesses to ground truth for types.
    args, result = entry.signature
    if entry.method == "syntax":
        args, result = (ANY,) * len(args), ANY
    else:
        args = tuple(
            ANY if f"arg{i}" in entry.ambiguous else a for i, a in enumerate(args)
        )
        result = ANY if "result" in entry.ambiguous else result
    signature = args, result
    contract, typed, _ = annotations(source, signature, events)
    if entry.method == "syntax":
        typed = [-1] * len(typed)
    bits = abstract(source, signature)
    return contract, [bits[i] for i in _COLUMNS], typed


def first_error(target, observed):
    """Zero-based first mismatching action, or -1 without a comparable action."""
    stop = min(len(target), len(observed))
    left, right = target[:stop], observed[:stop]
    # Padding, a missing/invalid draft marker and a one-sided end are not actions.
    boundary = (left.ne(right) | left.le(1) | right.le(1)).nonzero()
    if not len(boundary):
        return -1
    index = int(boundary[0, 0])
    return index if left[index] > 1 and right[index] > 1 else -1


def compile_course(train, info, shadow):
    """Extend the unchanged teacher course using a verified training shadow map."""
    train = list(train)
    entries, signatures = build(train)
    if info.get("training", signatures["training"]) != signatures["training"]:
        raise ValueError("training SHA does not match supplied rows")
    if {hashed(code) for code in entries} != shadow.keys():
        raise ValueError("shadow keys must match accepted training programs exactly")
    wanted = {question for question, _ in shadow.values()}
    raw = defaultdict(set)
    for question, source, _ in train:
        if question in wanted:
            raw[question].add(source)
    data = original(train, info)
    _compact_vocabulary(data)
    spec = data["spec"]
    lookup = SimpleNamespace(
        tags=spec["tags"],
        actions={a: i for i, a in enumerate(spec["symbols"]) if i >= 2},
    )
    contracts, structures, kinds, drafts, receipt = [], [], [], [], []
    counts = Counter()
    for (code, entry), row in zip(entries.items(), data["rows"], strict=True):
        key = hashed(code)
        question, answer = shadow[key]
        if answer is not None and not isinstance(answer, str):
            raise ValueError("shadow answer must be text or absent")
        events = _aligned_events(raw[question], code)
        _, _, target, _, index = row
        if index != len(contracts) or [spec["symbols"][i] for i in target.tolist()] != [
            e[2] for e in events
        ]:
            raise ValueError("repair supervision is not aligned to parent actions")
        contract, structure, typed = _labels(code, entry, events)
        contracts.append(contract)
        structures.append(structure)
        kinds.append(torch.tensor(typed, dtype=torch.long))

        # Reuse the inference parser, including its sentinel for unsupported drafts.
        observed = ReasonWriter.parse_draft(lookup, answer)
        wrong = not torch.equal(observed[:, 0], target)
        divergence = first_error(target, observed[:, 0])
        if observed[0, 0] == 1:
            counts["unavailable"] += 1
        elif not wrong:
            counts["identical"] += 1
        elif divergence >= 0:
            counts["divergent"] += 1
        else:
            counts["unpaired_end"] += 1
        drafts.append((vector(question, spec["vocab"]), observed, wrong, divergence))
        receipt.append((key, hashed(question), hashed(answer), divergence))
    data["repair"] = {
        "contracts": torch.tensor(contracts, dtype=torch.long),
        "structure": torch.tensor(structures, dtype=torch.float32),
        "kinds": kinds,
        "drafts": drafts,
    }
    data["stats"]["repair"] = {
        "signatures": signatures,
        "shadow": hashed(receipt),
        "counts": dict(counts),
        "typed_actions": sum(int(t.ge(0).sum()) for t in kinds),
        "typed_fields": int(data["repair"]["contracts"][:, 1:].ge(0).sum()),
        "cues": hashed(CUES),
        "labels": hashed((contracts, structures, [t.tolist() for t in kinds])),
    }
    return data


def batches(data, rng, size, epoch, total, *, shadow_rate=0.72):
    """Select a real shadow and its exact question, or a clean fit-side control."""
    labels = data["repair"]
    rows = sorted(data["rows"], key=lambda r: len(r[2]) + rng.randrange(22))
    chunks = [rows[i : i + size] for i in range(0, len(rows), size)]
    rng.shuffle(chunks)
    for pack in chunks:
        forms, states, targets, marks, ids = zip(*pack, strict=True)
        picks = [
            labels["drafts"][i]
            if rng.random() < shadow_rate
            else (rng.choice(choices), data["drafts"][i], False, -1)
            for i, choices in zip(ids, forms, strict=True)
        ]
        prompts, drafts, wrong, first = zip(*picks, strict=True)
        inputs = pad(prompts)
        if epoch <= total * 0.8:
            # Preserve the character channel, padding and the entire causal prefix.
            inputs[:, :, 1:].masked_fill_(torch.rand((*inputs.shape[:2], 1)) < 0.16, 0)
        indices = list(ids)
        auxiliary = (
            labels["contracts"][indices],
            labels["structure"][indices],
            pad_sequence(
                [labels["kinds"][i] for i in ids], batch_first=True, padding_value=-1
            ),
            torch.tensor(first, dtype=torch.long),
        )
        yield (
            inputs,
            pad(states),
            pad(targets),
            pad(marks),
            data["attributes"][indices],
            data["positive"],
            pad([data["drafts"][i] for i in ids]),
            pad(drafts),
            torch.tensor(wrong, dtype=torch.float32),
            auxiliary,
        )
