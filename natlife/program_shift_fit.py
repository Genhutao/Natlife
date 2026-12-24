"""Three graph settings, eleven inherited programs and two plain step-bounded walks.

The same aligned writer and graph reader are used in both principal arms.
No evaluation imports. No target program or insertion for a composed case.
"""

import json
from collections import Counter
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .continual import digest
from .program_general import Aligned, Generator
from .program_general_course import IGNORE
from .program_general_fit import align, fit_actions, save_new, setup
from .program_paired_fit import MODEL as PAIRED
from .program_paired_fit import REPORT as PRIOR
from .program_paired_fit import metadata, teaching
from .program_semantic import Reader, encode, ngrams
from .program_semantic_fit import RESULTS, ROOT, STORE, check, peak, stamped
from .program_shift_course import DIMS, records
from .program_shift_lessons import SEED_TEXT, lessons

REPORT = RESULTS / "program_shift_training.json"
MODEL = STORE / "program_shift.pt"
EPOCHS = 11
BATCH = 256


def sources():
    return {
        **metadata(),
        **{
            n: digest(ROOT / n)
            for n in (
                "program_shift_course.py",
                "program_shift_lessons.py",
                "program_shift_fit.py",
            )
        },
    }


def old():
    info = json.loads(PRIOR.read_text(encoding="utf8"))
    check(
        digest(PAIRED) == info["weights"]
        and info["source"] == metadata()
        and stamped(teaching()) == info["text"],
        "prior drift",
    )
    return torch.load(PAIRED, weights_only=True, map_location="cpu")


def writer(data):
    slots, vocab, on, sym = align(data)
    sizes = (len(on), len(sym))
    net = Aligned(*sizes, len(vocab))
    stats = fit_actions(
        net, tuple(torch.arange(v) for v in sizes), (torch.tensor(on), torch.tensor(sym))
    )
    return dict(sizes=sizes, slots=slots, vocab=vocab, model=net.state_dict()), dict(
        **stats, slots=len(slots), vocabulary=len(vocab)
    )


def evidence(rows):
    # A token is useful when it distinguishes alternatives among samples
    # that teach the same axis. Rare observations get lower prior weight.
    totals = Counter()
    counts = [[Counter() for _ in range(width)] for width in DIMS]
    sizes = Counter()
    for q, y in rows:
        terms = ngrams(q)
        totals.update(terms)
        for axis, label in enumerate(y):
            if label != IGNORE:
                sizes[axis, label] += 1
                counts[axis][label].update(terms)
    terms = sorted(w for w, n in totals.items() if n >= 3)
    columns = []
    all_counts = torch.tensor([totals[w] for w in terms])
    for axis, items in enumerate(counts):
        raw = torch.tensor([[c[w] for c in items] for w in terms], dtype=torch.float32)
        rel = raw / torch.tensor([sizes[axis, i] for i in range(len(items))])
        rel = rel / rel.amax(1, keepdim=True).clamp(min=1e-8)
        contrast = (rel - rel.mean(1, keepdim=True)).clamp_min(0)
        weight = (raw.sum(1) / (all_counts + 4)).sqrt()
        columns.append(weight[:, None] * contrast)
    gain = torch.tensor([0.52 if len(w) == 1 else 1.0 for w in terms])
    limit = F.pad(torch.cat(columns, 1) * gain[:, None], (0, 0, 1, 0))
    return {w: i + 1 for i, w in enumerate(terms)}, limit


def language(rows):
    words, limit = evidence(rows)
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(encode(q, words)) for q, _ in rows], batch_first=True
    )
    y = torch.tensor([v for _, v in rows])
    rng = Random(SEED_TEXT)
    torch.manual_seed(SEED_TEXT)
    model = Reader(len(words) + 1, DIMS)
    with torch.no_grad():
        model.pool.weight.copy_(limit * 1.6)
    opt = torch.optim.AdamW(model.parameters(), lr=0.037, weight_decay=0.03)
    history = []
    item = list(range(len(rows)))
    for i in range(EPOCHS):
        rng.shuffle(item)
        correct = 0
        for start in range(0, len(rows), BATCH):
            ids = item[start : start + BATCH]
            inp, target = x[ids], y[ids].T
            inp.masked_fill_(torch.rand(inp.shape) < 0.26, 0)
            logits = model(inp)
            loss = sum(
                F.cross_entropy(v, t, reduction="sum") for v, t in zip(logits, target, strict=True)
            )
            opt.zero_grad(set_to_none=True)
            (loss / target.ne(IGNORE).sum().clamp_min(1)).backward()
            opt.step()
            with torch.no_grad():
                model.pool.weight.copy_(torch.minimum(model.pool.weight.clamp_min(0), limit * 5))
                correct += sum(
                    int((t == v.argmax(-1)).sum()) for t, v in zip(target, logits, strict=True)
                )
        history.append(round(correct / int(y.ne(IGNORE).sum()), 6))
        print("epoch", i + 1, history[-1], flush=True)
    learned = dict(words=words, widths=DIMS, reader=model.state_dict())
    stats = dict(
        rows=len(rows),
        terms=len(words),
        parameters=model.pool.weight.numel(),
        labels=int(y.ne(IGNORE).sum()),
        active=int(model.pool.weight.gt(0).sum()),
        steps=EPOCHS * ((len(rows) + BATCH - 1) // BATCH),
        masked_accuracy=history,
    )
    return learned, stats


def control(language, prior):
    # Only the prior's four non-graph heads. Union coordinates to preserve
    # all features; no input or field-dependent routing at inference.
    words = {w: i + 1 for i, w in enumerate(sorted(set(language["words"]) | set(prior["words"])))}
    net = Reader(len(words) + 1, DIMS)
    with torch.no_grad():
        for bank, source, target in ((language, 0, 0), (prior, prior["widths"][0], DIMS[0])):
            table = bank["reader"]["pool.weight"]
            cols = DIMS[0] if target == 0 else sum(DIMS[1:])
            net.pool.weight[[words[w] for w in bank["words"]], target : target + cols] = table[
                list(bank["words"].values()), source : source + cols
            ]
    return dict(words=words, widths=DIMS, reader=net.state_dict())


def fit():
    setup()
    check(not REPORT.exists() and not MODEL.exists(), "sealed fit")
    t = monotonic()
    before = sources()
    parent = old()
    data = list(records())
    check(
        len(data) == 13 and all(not (f[0] and (f[2] or f[4])) and not (f[2] and f[4]) for f, p in data),
        "invalid supervision",
    )
    rows = lessons()
    print("programs", len(data), "language", len(rows), flush=True)
    decoder, stats = writer(data)
    reader, linguistic = language(rows)
    comparison = control(reader, parent["local"])
    for net in (reader, comparison):
        model = Generator(dict(local=net, aligned=decoder))
        check(all(model.decode(f) == s for f, s in data), "lesson reconstruction")
    check(before == sources(), "changed sources")
    with MODEL.open("xb") as f:
        torch.save(dict(local=reader, aligned=decoder, control=comparison), f)
    info = dict(
        seed=SEED_TEXT,
        device="cpu",
        threads=torch.get_num_threads(),
        source=before,
        weights=digest(MODEL),
        parent=digest(PAIRED),
        parent_fit=digest(PRIOR),
        programs=len(data),
        program_sha256=stamped(data),
        text=stamped(rows),
        language=linguistic,
        writer=stats,
        seconds=round(monotonic() - t, 2),
        peak_mib=peak(),
    )
    print(save_new(REPORT, info), info["seconds"], info["peak_mib"], flush=True)


if __name__ == "__main__":
    fit()
