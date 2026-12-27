"""Train the current-turn encoder on CPU from a seed, without any checkpoints.

    python -m natlife.utterance_scope_train --version v1
    python -m natlife.utterance_scope_train --version v2
    python -m natlife.utterance_scope_eval

Every optimization row is included in the ordered digest. Sorting within
random blocks reduces padding. No evaluation text is imported here.
"""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
import math
import platform
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .utterance_scope import CHECKPOINT, CONTRASTS, ROOT, SCHEMA, ScopeNet
from .utterance_scope_course import stream as original_stream
from .utterance_scope_contrasts import stream as contrast_stream

SEED = 706391
STEPS = 4200
BATCH = 48
BLOCK = 6
VOCAB_ROWS = 12000
STREAMS = {"v1": original_stream, "v2": contrast_stream}
PATHS = {"v1": CHECKPOINT, "v2": CONTRASTS}
SOURCES = ("utterance_scope", "utterance_scope_train", "utterance_scope_course",
           "statement_source_course", "statement_source_transfer", "statement_source")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(seed, batch=BATCH, version="v2"):
    data = STREAMS[version](seed)
    rng = Random(seed + 1)
    while True:
        pool = sorted(islice(data, batch * BLOCK), key=lambda ex: len(ex.text))
        order = list(range(BLOCK))
        rng.shuffle(order)
        for i in order:
            yield pool[i*batch:(i+1)*batch]


def update(hasher, block):
    for ex in block:
        hasher.update(json.dumps(
            [ex.text, ex.shape, ex.spans], ensure_ascii=False, separators=(",", ":")
        ).encode() + b"\n")


def objective(net, batch):
    ids = net.encode([ex.text for ex in batch])
    labels, tags, enters, leaves = zip(*(ex.labels() for ex in batch), strict=True)
    target = torch.tensor([t + [-100] * (ids.size(1) - len(t)) for t in tags])
    noisy = ids.masked_fill((torch.rand_like(ids, dtype=torch.float) < 0.025) & ids.ne(0), 1)
    route, acts, gaps = net(noisy)
    action = F.cross_entropy(acts.transpose(1, 2), target, reduction="none")
    action = (action.sum(1) / ids.ne(0).sum(1)).mean()
    shape = F.cross_entropy(route, torch.tensor(labels))
    boundaries = torch.tensor((enters, leaves)).T
    active = boundaries.ne(-100)
    gap = F.cross_entropy(gaps.transpose(1, 2)[active], boundaries[active], reduction="sum")
    gap = gap / active.sum().clamp_min(1)
    return shape + action + 0.65 * gap


def train(steps=STEPS, seed=SEED, batch=BATCH, version="v2", path=None, report=None):
    import psutil

    path = path or PATHS[version]
    report = report or ROOT / "results" / (path.stem + "_train.json")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    clock = monotonic()
    vocab = "".join(sorted({c for ex in islice(STREAMS[version](seed), VOCAB_ROWS) for c in ex.text}))
    data = rows(seed, batch, version)
    checksum, counts = sha256(), Counter()
    net = ScopeNet(vocab)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    process = psutil.Process()
    peak = 0
    history = []
    total = 0.0
    dependencies = (*SOURCES, "utterance_scope_contrasts")
    sources = {s + ".py": digest(ROOT / (s + ".py")) for s in dependencies}
    for step in range(1, steps + 1):
        block = next(data)
        update(checksum, block)
        counts.update(ex.shape for ex in block)
        scale = min(1.0, 0.2 + step / 120) * (
            0.20 + 0.80 * (1 + math.cos(math.pi * step / steps)) / 2
        )
        optimizer.param_groups[0]["lr"] = 0.003 * scale
        optimizer.zero_grad(set_to_none=True)
        loss = objective(net, block)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        total += float(loss.detach())
        if step % 200 == 0 or step == steps:
            info = process.memory_info()
            peak = max(peak, getattr(info, "peak_wset", info.rss))
            record = dict(step=step, objective=round(total / ((step-1)%200 + 1), 5),
                          seconds=round(monotonic() - clock, 2), peak_mib=round(peak / 2**20, 2))
            history.append(record)
            print(record, flush=True)
            total = 0.0
        if step % 1000 == 0 or step == steps:
            path.parent.mkdir(exist_ok=True)
            checkpoint = dict(schema=SCHEMA, model=net.state_dict(), vocab=vocab,
                              seed=seed, step=step, batch=batch, row_sha256=checksum.hexdigest())
            tmp = path.with_suffix(".tmp")
            torch.save(checkpoint, tmp)
            tmp.replace(path)
            result = dict(
                purpose="Synthetic Chinese current-turn scope training only. No API or memory writes.",
                version=version, seed=seed, steps=step, requested_steps=steps, batch=batch,
                rows=step * batch,
                block=BLOCK, vocab_rows=VOCAB_ROWS, characters=len(vocab), shapes=counts,
                row_sha256=checksum.hexdigest(), checkpoint=path.name, sha256=digest(path),
                parameters=sum(p.numel() for p in net.parameters()),
                sources_sha256=sources, threads=torch.get_num_threads(), device="cpu",
                python=platform.python_version(), torch=str(torch.__version__), history=history,
            )
            report.parent.mkdir(exist_ok=True)
            report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--version", choices=tuple(STREAMS), default="v2")
    args = parser.parse_args()
    train(**vars(args))

