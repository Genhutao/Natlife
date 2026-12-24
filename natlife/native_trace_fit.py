"""Fit cue binding and recovery on synthetic observations, using no user data."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from fusion.frozen import DEFAULT_SOUL_DIR

from .native_binding_lessons import initial, synthetic
from .native_binding_transfer import exercise
from .native_trace import CAP, EOS, FIELDS, SEED, STEPS, Trace, batch, spectrum
from .reading_replay import norm
from .spoken_fit import example, load_data

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "results"
STORE = ROOT / "adapters"
REGRESSION = REPORT / "native_studio192_624932_36_x1.json"
SOURCES = ("native_trace.py", "native_trace_fit.py", "spoken_fit.py", "native_binding_lessons.py",
           "native_binding_transfer.py", "native_encounter.py", "data/spoken_lessons.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def write_report(path, report):
    with path.open("x", encoding="utf8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def base(network=Trace):
    from fusion.working_set import REPO_ROOT

    sys.path.insert(0, str(REPO_ROOT / "external" / "Adhara2"))
    from neural.tokenizer import ByteBPETokenizer, EOS_ID, PAD_ID

    if (EOS_ID, PAD_ID) != (EOS, 0):
        raise ValueError("special-token mismatch")
    state = torch.load(DEFAULT_SOUL_DIR / "soul.pt", weights_only=True, mmap=True,
                       map_location="cpu")["state_dict"]
    tok = ByteBPETokenizer.load(DEFAULT_SOUL_DIR / "tokenizer.json")
    curves = [{key: spectrum(state[f"blocks.{i}.memory.{key}_init"]) for key in ("W1", "W2")}
              for i in range(20)]
    net = network(state["tok_emb.weight"], state["blocks.19.memory.W1_init"])
    return tok, net, curves


def labels(row):
    text, facts = row
    label = [0 if not facts else 2 if facts[0][-1] else 1]
    endpoints = []
    for slot in range(2):
        field, *args = facts[slot] if len(facts) > slot else ("none", "", "", "")
        label.append(FIELDS.index(field))
        for word in args:
            start = text.index(word) + 1 if word else 0
            endpoints.extend([start, start + len(word) - 1 if word else 0])
    return label + endpoints


def protect():
    rows = json.loads(REGRESSION.read_text(encoding="utf8"))["groups"]
    return {fingerprint(e[0]) for group in rows.values() for row in group for e in row["events"]}


def make_batch(corpus, r, index, seed, blocked, ledger, counters):
    examples = [initial((index - 1) * 6 + k, seed) for k in range(6)]
    examples.extend(example(corpus, r, r.choice(tuple(corpus["variants"]))) for _ in range(5))
    examples.extend(exercise(r) for _ in range(5))
    examples.extend(synthetic(r) for _ in range(4))
    quote = r.choice(examples[:6])[0][0]
    prefix, suffix = r.choice((("如果", "会怎样？"), ("我没说过“", "”。"),
                               ("请把「", "」翻译一下。"), ("假设", "这是真的么？")))
    examples.append(((prefix + quote + suffix, ()), ("这是造句练习：" + quote, ())))
    examples.append(((r.choice(corpus["nonfacts"]), ()), (r.choice(corpus["nonfacts"]), ())))
    clean = []
    for event, query in examples:
        if fingerprint(event[0]) in blocked:
            counters["blocked_events"] += 1
            continue
        if max(len(event[0]), len(query[0])) >= CAP:
            counters["too_long"] += 1
            continue
        clean.append((event, query))
        for side, row in zip(("event", "query"), (event, query), strict=True):
            ledger[side].add(fingerprint(row[0]))
    return clean


def semantic_loss(out, target):
    boundaries = target[:, 3:].flatten()
    op = F.cross_entropy(out.role, target[:, 0])
    cls = F.cross_entropy(out.field.flatten(0, 1), target[:, 1:3].flatten())
    local = F.cross_entropy(out.spans.flatten(0, 3), boundaries, reduction="none")
    weights = 1 + 2.5 * boundaries.ne(0).float()
    return op + cls * 1.4 + 4.0 * (local * weights).sum() / weights.sum()


def pathway(net, item, out, pairs, tok, r):
    """Sample one output position per pair. Train through the native SiLU
    kernel, contracting the rank-one update before materializing dense W2.
    Equivalence to dense storage for one binding is unit-tested separately.
    """
    indices, step, goal, identity = [], [], [], []
    for i, ((_, events), (_, query)) in enumerate(pairs):
        if not events or not query or events[0][:3] != query[0][:3]:
            continue
        y = [t for char in events[0][-1] for t in tok.encode(char, allow_special=False)] + [EOS]
        if len(y) > STEPS:
            continue
        pos = r.randrange(len(y))
        indices.append(2*i)
        step.append(pos)
        goal.append(y[pos])
        identity.append(events[0][:3])
    if not indices:
        raise RuntimeError("no trainable pairs")
    rows = torch.tensor(indices)
    step = torch.tensor(step)[:, None]
    w1 = net.w1()
    k = net.phi(out.cue[rows], step, w1).squeeze(2)
    q = net.phi(out.cue[rows + 1, :1], step, w1).squeeze(2)
    v = net.pack(net.values(item.select(rows), out.spans[rows], step), step).squeeze(2)
    strength = 1 - out.field[rows].softmax(-1)[..., :1]
    v = v * strength * out.role[rows].softmax(-1)[:, 2, None, None]
    y = (q @ k.transpose(1, 2) @ v).squeeze(1)
    expected = net.pack(net.vectors[torch.tensor(goal)][:, None, None], step)[:, 0, 0]
    # Competing events from the same batch. Identical semantic addresses
    # can legitimately match, so do not label those as negatives.
    disjoint = torch.tensor([a != b for a, b in zip(identity, identity[-1:] + identity[:-1])])
    other = q @ k.roll(1, 0).transpose(1, 2) @ v.roll(1, 0)
    fit = (y - expected).square().sum(-1)
    cross = other.square().sum(-1).flatten()
    objective = fit.mean() + 0.7 * (disjoint * cross).mean()
    return objective, int(((net.content(y) * expected).sum(-1) > 0.70).sum()), len(indices)


def train(tag="v1", steps=3500, seed=SEED, *, curriculum=None):
    if not tag.isalnum() or steps < 1:
        raise ValueError("invalid run")
    file = STORE / f"native_trace_{tag}.pt"
    path = REPORT / f"native_trace_fit_{tag}.json"
    if file.exists() or path.exists():
        raise FileExistsError(tag)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    tok, net, curves = base(curriculum.network if curriculum else Trace)
    data = load_data()
    ledger = {"event": set(), "query": set()}
    blocked = protect()
    meta = curriculum.initialize(net, ledger, blocked) if curriculum else {}
    sources = SOURCES + (curriculum.sources if curriculum else ())
    lr = curriculum.lr if curriculum else 0.0018
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.009, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00013)
    log, totals, window = [], Counter(), Counter()
    start = monotonic()
    for i in range(1, steps + 1):
        samples = make_batch(data, r, i, seed, blocked, ledger, totals)
        if curriculum:
            curriculum.extend(samples, r, blocked, ledger, totals)
        rows = [part for pair in samples for part in pair]
        item = batch(tok, [row[0] for row in rows])
        target = torch.tensor([labels(row) for row in rows])
        out = net(item)
        loc = semantic_loss(out, target)
        assoc, hits, n = pathway(net, item, out, samples, tok, r)
        loss = loc + min(2.4, i / 140) * assoc
        if curriculum:
            loss = loss + 0.85 * curriculum.contrast(net, out, samples)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            pred = torch.cat([out.role.argmax(-1, keepdim=True), out.field.argmax(-1),
                              out.spans.argmax(-1).flatten(1)], 1)
            window.update(exact=int((pred == target).all(1).sum()), rows=len(rows), vector=hits,
                          pairs=n, frame_grad=int(net.frame_gain.grad.norm() > 0),
                          boundary_loss=float(loc), memory_loss=float(assoc), steps=1)
        if i in (1, 20, 100) or i % 250 == 0 or i == steps:
            status = dict(step=i, seconds=round(monotonic() - start, 2),
                          **{k: v if k not in ("boundary_loss", "memory_loss") else round(v/window["steps"], 6)
                             for k, v in window.items()})
            log.append(status)
            print(i, status["seconds"], f'labels={window["exact"]}/{window["rows"]}',
                  f'memory={window["vector"]}/{window["pairs"]}', status["memory_loss"], flush=True)
            totals.update(window)
            window.clear()
    manifest = {k: sorted(values) for k, values in ledger.items()}
    info = dict(**meta, seed=seed, steps=steps, torch=str(torch.__version__), threads=torch.get_num_threads(),
                model=digest(DEFAULT_SOUL_DIR / "soul.pt"), tokenizer=digest(DEFAULT_SOUL_DIR / "tokenizer.json"),
                training_inputs={k: digest(ROOT / k) for k in sources},
                blocked=digest(REGRESSION), unique={k: len(v) for k, v in ledger.items()},
                parameters=sum(p.numel() for p in net.parameters()),
                active_gradients=sum(p.numel() for p in net.parameters() if p.grad is not None and p.grad.norm() > 0),
                frame_gain_norm=float(net.frame_gain.detach().norm()),
                training_metrics="Labels are all span and role annotations. Memory is an aligned vector "
                                 "at one sampled token including EOS, never a free-generation score.")
    with file.open("xb") as out:
        torch.save(dict(state=net.state_dict(), ledger=manifest, info=info), out)
    write_report(path, dict(info=info, sha256=digest(file), totals=dict(totals), windows=log,
                            prior_spectrum=curves))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=SEED)
    train(**vars(parser.parse_args()))
