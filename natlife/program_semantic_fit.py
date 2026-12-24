"""Fit the local reader and next-token writer from elementary teaching data."""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic
import json

import psutil
import torch
from torch.nn import functional as F

from .continual import digest
from .program_provenance import fingerprint
from .program_semantic import BOS, CONTEXT, EOS, LEXEME, Emitter, Reader, Writer, encode, feature, ngrams
from .program_semantic_course import WIDTHS, corpus, descriptions, lessons, teaching_program

ROOT = Path(__file__).resolve().parent
STORE = ROOT / "adapters"
RESULTS = ROOT / "results"
SEED = 359213
COPIES = 320
FILES = ("program_semantic.py", "program_semantic_fit.py", "program_semantic_course.py")


def conf():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def check(ok, error):
    if not ok:
        raise ValueError(error)


def peak():
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 1048576, 1)


def stamped(obj):
    return fingerprint(json.dumps(obj, ensure_ascii=False, sort_keys=True))


def save(path, value):
    from .induction_eval import commit
    if path.exists():
        raise FileExistsError(path)
    return commit(path, value)


def sources():
    return {p: digest(ROOT / p) for p in FILES}


def has_intervention(pairs, axis):
    """All alternative tokens must occur together at a fixed background."""
    peers = defaultdict(set)
    alternatives = {f[axis] for f, _ in pairs}
    for fields, _ in pairs:
        fixed = fields[:axis] + fields[axis + 1:]
        peers[fixed].add(fields[axis])
    return any(group == alternatives for group in peers.values())


def pos_table(records, widths, grounded=True):
    """Supervise only typed splits explaining every next-token observation.

    An occurrence uses the shortest suffix with deterministic continuation
    given zero or one axis. The token probabilities are learned separately.
    """
    vocab = sorted({w for _, src in records for w in LEXEME.findall(src)} | {BOS, EOS})
    vocab.insert(0, "<unknown>")
    ids = {w: i for i, w in enumerate(vocab)}
    rows = []
    buckets = defaultdict(set)
    for fields, code in records:
        prefix = [ids[BOS]]
        for token in LEXEME.findall(code) + [EOS]:
            target = ids[token]
            rows.append((prefix[-CONTEXT:], fields, target))
            for n in range(1, min(len(prefix), CONTEXT) + 1):
                buckets[tuple(prefix[-n:])].add((fields, target))
            prefix.append(target)
    split = {}
    for key, pairs in buckets.items():
        if len({y for _, y in pairs}) == 1:
            split[key] = -1
            continue
        for axis, width in enumerate(widths):
            by_value = {(f[axis], y) for f, y in pairs}
            if (len(by_value) == len({v for v, _ in by_value})
                    and (not grounded or has_intervention(pairs, axis))):
                split[key] = axis
                break
    gates = {}
    size = 0
    for prefix, fields, _ in rows:
        key = next((tuple(prefix[-n:]) for n in range(1, len(prefix) + 1)
                    if tuple(prefix[-n:]) in split), None)
        check(key is not None, "unexplained continuation of " + "".join(vocab[i] for i in prefix))
        if key not in gates:
            axis = split[key]
            gates[key] = (axis, size)
            size += widths[axis] if axis >= 0 else 1
    pairs = sorted({(feature(p, f, gates), y) for p, f, y in rows})
    check(len({x for x, y in pairs}) == len(pairs), "contradictory split")
    return vocab, gates, size, torch.tensor(pairs).T.contiguous(), len(rows)


def fit_emitter(records, grounded=True):
    vocab, gates, size, (x, y), count = pos_table(records, WIDTHS, grounded)
    model = Emitter(size, len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=.4, weight_decay=.01)
    for _ in range(20):
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    check(model(x).argmax(-1).eq(y).all(), "emitter fit failed")
    summary = dict(positions=count, vocabulary=len(vocab), gates=len(gates), active_rows=len(y),
                   rows=size, parameters=model.table.weight.numel(),
                   active_parameters=len(y)*len(vocab), branches=dict(Counter(str(a) for a, _ in gates.values())),
                   max_context=max(map(len, gates)), train_nll=round(float(loss.detach()), 6))
    return dict(vocab=vocab, gates=gates, size=size, emitter=model.state_dict()), summary


def reader_rows():
    rng = Random(SEED + 1)
    whole = corpus(SEED, COPIES)
    local = []
    for fields in lessons():
        for _ in range(120):
            for part, axes in zip(descriptions(fields, rng, clauses=True), ((0,), (1, 2), (3,), (4,)), strict=True):
                target = tuple(v if i in axes and (i != 2 or fields[1]) else -100 for i, v in enumerate(fields))
                local.append((part, target))
    return whole, local


def train_reader(whole, local):
    rng = Random(SEED)
    examples = []
    for q, fields in whole:
        # Do not learn "a monitor implies no rebate" from the disjoint course.
        a, b, c, d, e = fields
        examples.append((q, (a, b if b else -100, c if b else -100, d if d else -100, e)))
    examples += local
    lex = {word for q, _ in examples for word in ngrams(q)}
    words = {w: i + 1 for i, w in enumerate(sorted(lex))}
    data = [torch.tensor(encode(q, words)) for q, _ in examples]
    y = torch.tensor([t for _, t in examples])
    reader = Reader(len(words) + 1, WIDTHS)
    opt = torch.optim.AdamW(reader.parameters(), lr=.035, weight_decay=.03)
    history = []
    order = sorted(range(len(data)), key=lambda i: len(data[i]))
    for ep in range(15):
        chunks = [order[i:i+256] for i in range(0, len(order), 256)]
        rng.shuffle(chunks)
        n = right = 0
        for idx in chunks:
            xx = torch.nn.utils.rnn.pad_sequence([data[i] for i in idx], batch_first=True)
            xx.masked_fill_(torch.rand(xx.shape) < .28, 0)
            out = reader(xx)
            targets = y[idx].T
            loss = sum(F.cross_entropy(a, b, reduction="sum") for a, b in zip(out, targets)) / len(idx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            good = torch.stack([a.argmax(-1) == b for a, b in zip(out, targets)])
            right += int((good & targets.ne(-100)).sum())
            n += int(targets.ne(-100).sum())
        history.append(round(right / n, 6))
    return dict(words=words, reader=reader.state_dict(), widths=WIDTHS), dict(
        parameters=reader.pool.weight.numel(), examples=len(whole), clauses=len(local),
        terms=len(words), masked_accuracy=history, active_parameters=len(words) * sum(WIDTHS))


def main():
    conf()
    start = monotonic()
    source = sources()
    path = STORE / "program_semantic_v2.pt"
    report = RESULTS / "program_semantic_training_v2.json"
    check(not path.exists() and not report.exists(), "fit already exists")
    records = [(key, teaching_program(key)) for key in lessons()]
    decoder, d = fit_emitter(records)
    print("decoder", d, flush=True)
    whole, local = reader_rows()
    reader, r = train_reader(whole, local)
    package = dict(**reader, **decoder)
    plain, ablation = fit_emitter(records, grounded=False)
    writer = Writer(package)
    check(all(Writer(dict(**reader, **plain)).decode(f) == s for f, s in records),
          "unrestricted training baseline mismatch")
    check(all(writer.decode(f) == s for f, s in records), "free generation mismatch")
    check(source == sources(), "source drift")
    meta = dict(seed=SEED, threads=2, programs=len(records), data=stamped((records, whole, local)),
                source=source, torch=str(torch.__version__), reader=r, emitter=d, simple=ablation,
                seconds=round(monotonic()-start, 2), peak_mb=peak())
    with path.open("xb") as stream:
        torch.save(dict(fitted=package, simple=plain), stream)
    save(report, dict(meta, weights=digest(path)))
    print("reader", r, "seconds", meta["seconds"], "peak_mb",meta["peak_mb"])


if __name__ == "__main__":
    main()

