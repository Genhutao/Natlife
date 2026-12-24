"""Fit independent readings and two writers on the same elementary programs."""

from __future__ import annotations

import json
from collections import Counter
from difflib import SequenceMatcher
from random import Random
from time import monotonic

import psutil
import torch
from torch.nn import functional as F

from .continual import digest
from .program_general import Aligned, Generator
from .program_general_course import IGNORE, SEED, WIDTHS, corpus, elementary, lessons
from .program_semantic import Emitter, LEXEME, Reader, encode, ngrams
from .program_semantic_fit import RESULTS, ROOT, STORE, check, has_intervention, peak, pos_table, stamped

MODEL = STORE / "program_general_transfer.pt"
REPORT = RESULTS / "program_general_training.json"
FILES = ("program_general.py", "program_general_course.py", "program_general_fit.py",
         "program_semantic.py", "program_semantic_course.py", "program_semantic_fit.py")


def setup():
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity(process.cpu_affinity()[:2])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)


def save_new(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return digest(path)


def sources():
    return {name: digest(ROOT / name) for name in FILES}


def gate(pairs, labels):
    """Accept a changing action only if a one-field intervention explains it.

    Presence is evaluated first. A lexical choice may thus be conditional on
    the existence of an inserted expression, e.g. an additional comparison.
    """
    outcomes = {v for _, v in pairs}
    if len(outcomes) == 1:
        labels.append(next(iter(outcomes)))
        return -1, len(labels)-1, (0,)
    choices = []
    for axis in range(len(pairs[0][0])):
        table = {f[axis]: y for f, y in pairs}
        if all(table[f[axis]] == y for f, y in pairs) and has_intervention(pairs, axis):
            choices.append((axis, table))
    check(len(choices) == 1, "ambiguous or unsupported lexical intervention")
    axis, table = choices[0]
    observed = tuple(sorted(table))
    start = len(labels)
    labels.extend(table[k] for k in observed)
    return axis, start, observed


def align(records):
    """Align against the shortest course sequence. Keep no source at inference."""
    sequences = [(f, LEXEME.findall(source)) for f, source in records]
    anchor = min(sequences, key=lambda row: (len(row[1]), row[0]))[1]
    matrix = []
    for fields, tokens in sequences:
        row = {}
        matcher = SequenceMatcher(a=anchor, b=tokens, autojunk=False)
        for operation, a, b, start, end in matcher.get_opcodes():
            if operation == "equal":
                row.update({(a+j, 1, 0): t for j, t in enumerate(tokens[start:end])})
            elif operation in ("insert", "replace"):
                row.update({(a, 0, j): t for j, t in enumerate(tokens[start:end])})
        check([row[key] for key in sorted(row)] == tokens, "lossy alignment")
        matrix.append((fields, row))
    keys = sorted(set().union(*(set(row) for _, row in matrix)))
    vocabulary = sorted({word for _, tokens in sequences for word in tokens})
    ids = {t: i for i, t in enumerate(vocabulary)}
    present, symbols, slots = [], [], []
    for k in keys:
        on = gate([(f, int(k in row)) for f, row in matrix], present)
        symbol = gate([(f, ids[row[k]]) for f, row in matrix if k in row], symbols)
        slots.append((on, symbol))
    return slots, vocabulary, present, symbols


def fit_actions(model, x, labels):
    opt = torch.optim.AdamW(model.parameters(), lr=.4, weight_decay=.01)
    for _ in range(20):
        logits = model(*x)
        if not isinstance(logits, tuple):
            logits = (logits,)
        loss = sum(F.cross_entropy(out, gold) for out, gold in zip(logits, labels, strict=True))
        opt.zero_grad()
        loss.backward()
        opt.step()
    check(all(x.argmax(-1).eq(y).all() for x, y in zip(logits, labels, strict=True)), "action fit failed")
    return dict(parameters=sum(p.numel() for p in model.parameters()), nll=round(loss.item(), 6))


def fit_writers(records):
    slots, vocab, on, sym = align(records)
    sizes = (len(on), len(sym))
    net = Aligned(*sizes, len(vocab))
    stats = fit_actions(net, tuple(torch.arange(w) for w in sizes), (torch.tensor(on), torch.tensor(sym)))
    stats.update(slots=len(slots), vocab=len(vocab),
                 presence=dict(Counter(str(a[0]) for a, _ in slots)),
                 symbol=dict(Counter(str(b[0]) for _, b in slots)))
    learned = dict(sizes=sizes, slots=slots, vocab=vocab, model=net.state_dict())
    terms, gates, size, (x, y), steps = pos_table(records, WIDTHS, grounded=True)
    raw = Emitter(size, len(terms))
    other = fit_actions(raw, (x,), (y,))
    other.update(steps=steps, gates=len(gates), vocab=len(terms), active_rows=len(y))
    suffix = dict(size=size, gates=gates, vocab=terms, emitter=raw.state_dict())
    return dict(aligned=learned, suffix=suffix), dict(aligned=stats, suffix=other)


def contrasts(data, lexicon):
    """Bound a term's votes by the positive contrast across balanced classes."""
    counts = [[Counter() for _ in range(width)] for width in WIDTHS]
    totals = Counter()
    n = Counter()
    for text, target in data:
        terms = ngrams(text)
        totals.update(terms)
        for axis, label in enumerate(target):
            if label != IGNORE:
                counts[axis][label].update(terms)
                n[axis, label] += 1
    pieces = []
    for axis, classes in enumerate(counts):
        raw = torch.tensor([[c[w] for c in classes] for w in lexicon], dtype=torch.float32)
        focus = raw.sum(1) / torch.tensor([totals[w] + 1 for w in lexicon])
        norm = raw / torch.tensor([n[axis, label] for label in range(len(classes))])
        freq = norm / norm.amax(1, keepdim=True).clamp(min=1e-8)
        distinct = (freq - freq.mean(1, keepdim=True)).clamp(min=0.)
        pieces.append(focus[:, None] * distinct)
    scales = torch.tensor([min(len(w), 2) / 2 for w in lexicon])
    return F.pad(torch.cat(pieces, 1) * scales[:, None], (0, 0, 1, 0))


def language(data, batch):
    """Match optimizer steps and number of supervised field labels across readers."""
    lexicon = sorted({w for q, _ in data for w in ngrams(q)})
    words = {w: i+1 for i, w in enumerate(lexicon)}
    limit = contrasts(data, lexicon)
    reader = Reader(len(words) + 1, WIDTHS)
    with torch.no_grad():
        reader.pool.weight.copy_(limit * 1.5)
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(encode(q, words)) for q, _ in data], batch_first=True)
    y = torch.tensor([labels for _, labels in data])
    rng = Random(SEED + 1)
    torch.manual_seed(SEED + 1)
    opt = torch.optim.AdamW(reader.parameters(), lr=.04, weight_decay=.03)
    order = list(range(len(data)))
    history = []
    for _ in range(12):
        rng.shuffle(order)
        correct = 0
        for start in range(0, len(order), batch):
            ids = order[start:start+batch]
            batch_x = x[ids]
            batch_x.masked_fill_(torch.rand(batch_x.shape) < .30, 0)
            predicted = reader(batch_x)
            targets = y[ids].T
            loss = sum(F.cross_entropy(a, b, reduction="sum") for a, b in zip(predicted, targets, strict=True))
            opt.zero_grad()
            (loss / int(targets.ne(IGNORE).sum())).backward()
            opt.step()
            with torch.no_grad():
                reader.pool.weight.clamp_(min=0.)
                reader.pool.weight.copy_(torch.minimum(reader.pool.weight, limit * 6))
            correct += sum(int(a.argmax(-1).eq(b).sum()) for a, b in zip(predicted, targets, strict=True))
        history.append(round(correct / int(y.ne(IGNORE).sum()), 6))
    return dict(words=words, reader=reader.state_dict(), widths=WIDTHS), dict(
        terms=len(words), rows=len(y), labels=int(y.ne(IGNORE).sum()),
        parameters=reader.pool.weight.numel(), positive=int(reader.pool.weight.gt(0).sum()),
        steps=12*((len(data)+batch-1)//batch), masked_accuracy=history)


def training_data():
    programs = [(f, elementary(f)) for f in lessons()]
    local, full = corpus()
    whole = [(q, (graph, obj, discount, exact if discount else IGNORE, memory))
             for q, (graph, obj, discount, exact, memory) in full]
    return programs, local, whole


def fit():
    setup()
    check(not MODEL.exists() and not REPORT.exists(), "existing run")
    start = monotonic()
    source = sources()
    records, local, whole = training_data()
    package, stats = fit_writers(records)
    for name, rows, batch in (("local", local, 256), ("whole", whole, 64)):
        package[name], stats[name] = language(rows, batch)
    for metric in ("steps", "labels"):
        check(stats["local"][metric] == stats["whole"][metric], "reader training mismatch")
    for name in ("local", "suffix"):
        decoder = Generator(package, name)
        check(all(decoder.decode(f) == program for f, program in records), "training reconstruction failed")
    check(source == sources(), "source drift")
    with MODEL.open("xb") as stream:
        torch.save(package, stream)
    report = dict(threads=1, cpu_limit=2, device="cpu", seed=SEED, torch=str(torch.__version__),
                  source=source, data=stamped((records, local, whole)), weights=digest(MODEL),
                  programs=len(records), training_reconstructed=["aligned", "suffix"], stats=stats,
                  seconds=round(monotonic()-start, 2), peak_process_mib=peak())
    print(save_new(REPORT, report), report["seconds"], report["peak_process_mib"], flush=True)


if __name__ == "__main__":
    fit()
