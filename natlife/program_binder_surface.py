"""Expand the wording supervision, freeze every program-writing parameter.

This run draws only on the project's pre-existing public training curricula.
The additional questions describe operations that already occur in the
fitting split. No program or action is supplied for an additional wording.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from functools import lru_cache
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .induction_eval import commit
from .order_concepts import ConceptReader, canonical, chunks, factors, targets
from .order_concepts_fit import curriculum
from .order_course import corpus, held
from .order_fragments import fragments
from .order_reader import SLOTS
from .program_actions_run import hashed
from .program_binder import pad, sentence
from .program_binder_fit import RESULTS, ROOT, path, peak_mb, save_new, teaching
from .program_binder_reader import FIELDS
from .program_provenance import fingerprint

SEED = 510731
EXTRA = (
    "program_binder_reader.py", "program_binder_factors.py", "program_binder_surface.py",
    "order_variety.py", "order_concepts_fit.py", "order_fragments.py",
)


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(train):
    source, _ = corpus()
    known = {p for _, p in source}
    history = [row for row in train if row[2] != "ordered"]
    positives, rejections, _, _ = curriculum(history)
    verify(known == {p for _, p in positives}, "different combinations from the fit partition")
    verify(not any(held(p) for p in known), "withheld combination in additional training")
    snippets = fragments()
    positives = [(q, targets(p)) for q, p in positives]
    negatives = {q: {"support": 0} for q in rejections}

    @lru_cache(None)
    def arity(src):
        return len(ast.parse(src).body[0].args.args)

    for q, s, _ in history:
        negatives[q] = dict(support=0, arity=arity(s))
    partial = [(q, factors(a)) for q, a in snippets]
    examples = [*positives, *sorted(negatives.items()), *partial]
    sizes = Counter(positive=len(positives), negative=len(negatives), partial=len(partial), plans=len(known))
    return examples, dict(sizes)


def encode_data(examples, words, expected):
    columns = [sorted({a[k] for _, a in examples if k in a}) for k in FIELDS]
    verify(hashed(columns) == expected, "semantic field mapping differs from the parent")
    ids, y, masks = [], [], []
    known_characters = 0
    chars = 0
    for q, attrs in examples:
        text = sentence(q)
        items = [words.get(t, 1) for t in text]
        known_characters += sum(i != 1 for i in items)
        chars += len(items)
        ids.append(torch.tensor(items, dtype=torch.int32))
        masks.append((fingerprint(q), fingerprint(canonical(q)), fingerprint(text)))
        y.append([values.index(attrs[k]) if k in attrs else -100
                  for k, values in zip(FIELDS, columns, strict=True)])
    return columns, ids, torch.tensor(y), masks, (known_characters, chars)


def train(tag, epochs, rate, batch):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    rng = Random(SEED)
    start = monotonic()
    model_file = path(tag, ".pt")
    report_file = path(tag + "_training", ".json", RESULTS)
    log = path(tag + "_epochs", ".json")
    exposure = path(tag + "_exposure", ".json")
    for f in (model_file, report_file, log, exposure):
        if f.exists():
            raise FileExistsError(f)
    source_files = {k: digest(ROOT / k) for k in EXTRA}
    parent = path("b", ".pt")
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    previous = saved.pop("report")
    old = json.loads(path("b_training", ".json", RESULTS).read_text(encoding="utf8"))
    verify(dict(previous, sha256=digest(parent)) == old, "invalid frozen parent")
    fit, manifest, _ = teaching()
    verify(manifest == previous["manifest"], "teaching manifest changed")
    reader_record = json.loads(path("reader_training", ".json", RESULTS).read_text(encoding="utf8"))
    verify(reader_record["sha256"] == previous["reader"], "parent reader drift")
    examples, sizes = inventory(fit)
    print("training examples", sizes, flush=True)
    fields, x, y, coverage, chars = encode_data(examples, saved["vocab"], reader_record["labels"])
    verify(previous["factor_widths"] == list(map(len, fields)), "reader shape drift")
    question_hashes = dict(
        raw=sorted({a for a, _, _ in coverage}), canonical=sorted({b for _, b, _ in coverage}),
        encoded_text=sorted({c for _, _, c in coverage}),
    )
    data_id = hashed([(q, sorted(a.items())) for q, a in examples])
    del examples, coverage
    net = ConceptReader(len(saved["vocab"]) + 2, fields)
    state = saved["weights"]
    prev_state = {k.removeprefix("reader."): v for k, v in state.items() if k.startswith("reader.")}
    net.load_state_dict(prev_state)
    n = sum(p.numel() for p in net.parameters())
    verify(n == previous["fixed_parameters"], "reader dimension mismatch")
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.004, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=rate / 10)
    history = []
    print("setup", round(monotonic() - start, 1), "peak MiB", peak_mb(), "characters", chars, flush=True)
    for epoch in range(1, epochs + 1):
        all_loss = groups = correct = 0
        start_epoch = monotonic()
        for batch_ids in chunks(x, rng, batch):
            ids = pad([x[i] for i in batch_ids])
            corruption = rng.choice((0, 0.009, 0.018, 0.032))
            if corruption:
                ids.masked_fill_((torch.rand(ids.shape) < corruption) & ids.ne(0), 1)
            guesses = net(ids)
            expected = y[batch_ids]
            exact = torch.ones(len(batch_ids), dtype=torch.bool)
            loss = 0
            for i, logits in enumerate(guesses):
                labels = expected[:, i]
                scale = 1.0 if i < len(SLOTS) else 0.35
                loss += scale * F.cross_entropy(logits, labels, reduction="sum") / labels.ne(-100).sum().clamp(min=1)
                exact &= (logits.argmax(-1) == labels) | (labels == -100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            groups += len(batch_ids)
            correct += int(exact.sum())
            all_loss += float(loss.detach()) * len(batch_ids)
        schedule.step()
        history.append(dict(
            epoch=epoch, examples=groups, exact=correct, loss=round(all_loss / groups, 6),
            seconds=round(monotonic() - start_epoch, 2),
            elapsed=round(monotonic() - start, 2), peak_mb=peak_mb(),
        ))
        commit(log, history)
        print(history[-1], flush=True)
    for key, item in net.state_dict().items():
        state["reader." + key] = item
    reference = torch.load(parent, map_location="cpu", weights_only=True)["weights"]
    changed = [key for key in state if not torch.equal(state[key], reference[key])]
    verify(changed and all(k.startswith("reader.") for k in changed), "non-reader parameter changed")
    verify(digest(parent) == old["sha256"], "parent model changed")
    verify(source_files == {k: digest(ROOT / k) for k in EXTRA}, "source drift")
    exposure_hash = commit(exposure, question_hashes)
    report = dict(
        tag=tag, architecture="factored", seed=SEED, epochs=epochs, rate=rate, batch=batch, cpu_threads=1,
        torch=str(torch.__version__), manifest=manifest, training=previous["training"],
        parameters=previous["parameters"], fixed_parameters=previous["parameters"] - n,
        gradient_connected=n, changed_tensors=changed, parent=digest(parent),
        factor_widths=previous["factor_widths"], extra_sources=source_files,
        auxiliary=dict(stream=data_id, sizes=sizes, labels=reader_record["labels"], vocabulary_coverage=list(chars),
                       exposure=exposure_hash, training_sources="Previous public ordered wording and cue curricula"),
        steps=history, peak_mb=peak_mb(),
        scope="Freeze B except its reader. Extra fitting paraphrases, matched incompatible requirements "
              "and partial labels. No new programs or operation combinations.",
    )
    save_new(dict(**saved, report=report), model_file)
    commit(report_file, dict(report, sha256=digest(model_file)))
    print("trained", digest(model_file), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--epochs", type=int, default=9)
    parser.add_argument("--batch", type=int, default=160)
    parser.add_argument("--rate", type=float, default=0.0024)
    train(**vars(parser.parse_args()))

