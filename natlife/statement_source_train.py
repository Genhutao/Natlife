"""CPU-only supervised source, scope and role binding on original synthetic events."""

import argparse
from hashlib import sha256
import json
import random
import time

import torch
from torch.nn import functional as F

from .statement_source import (
    BEGIN, CHECKPOINT, FORMAT, ROOT, SLOTS, STATUS, TAGS, SourceNet, encode,
)
from .statement_source_course import MAX_DEPTH
from .statement_source_transfer import draw


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def targets(examples):
    ids = encode([e.text for e in examples])
    labels = torch.zeros_like(ids)
    states = torch.zeros_like(ids)
    rows = []
    for b, ex in enumerate(examples):
        labels[b, 1:len(ex.tags)+1] = torch.tensor(ex.tags)
        for c in ex.claims:
            first, last = c.place
            states[b, first+1:last+1] = STATUS.index(c.status)
            values = [(span[0]+1 if (span := getattr(c, k)) else 0) for k in SLOTS]
            rows.append((b, first+1, *values))
    return ids, labels, states, torch.tensor(rows, dtype=torch.long).reshape(-1, 2+len(SLOTS))


def objective(net, examples, *, replace=0.14):
    ids, tags, states, anchors = targets(examples)
    real = ids >= 3
    jitter = torch.rand_like(ids, dtype=torch.float)
    change = ((tags >= min(BEGIN.values())) & (jitter < replace)) | (real & (jitter < 0.003))
    noisy = torch.where(change, torch.randint(3, 20995, ids.shape), ids)
    h, logits, classes = net(noisy)
    weights = torch.ones(len(TAGS))
    weights[0] = 0.6
    word = F.cross_entropy(logits[real], tags[real], weight=weights, label_smoothing=0.006)
    state_weight = torch.ones(len(STATUS))
    state_weight[0] = 0.045
    state = F.cross_entropy(classes[real], states[real], weight=state_weight)
    if len(anchors):
        b, start = anchors[:, 0], anchors[:, 1]
        links = net.pointers(h, noisy, b, start)
        bind = F.cross_entropy(links, anchors[:, 2:])
        with torch.no_grad():
            right = (links.argmax(1) == anchors[:, 2:]).all(1)
            right &= classes[b, start].argmax(-1).eq(states[b, start])
            right &= logits[b, start].argmax(-1).eq(BEGIN["place"])
            hits = int(right.sum())
    else:
        bind = 0.0
        hits = 0
    return 1.5 * word + state + 0.62 * bind, hits, len(anchors)


def save(net, path, threshold):
    tmp = path.with_suffix(".pending")
    torch.save(dict(
        format=FORMAT, status=STATUS, tags=TAGS, model=net.state_dict(), threshold=threshold,
    ), tmp)
    tmp.replace(path)


def train(*, steps=5000, seed=917343, size=24, name=CHECKPOINT.stem, rate=0.0025, threshold=0.48):
    if not name.startswith("statement_source") or not name.replace("_", "").isalnum():
        raise ValueError("invalid checkpoint name")
    if steps <= 0 or size <= 0:
        raise ValueError("positive counts required")
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = SourceNet().train()
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.012)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate * 0.09)
    info = dict(
        seed=seed, steps=steps, batch=size, rate=rate, max_depth=MAX_DEPTH, threshold=threshold,
        parameters=sum(p.numel() for p in net.parameters()),
        sources={
            file: digest(ROOT / file)
            for file in ("statement_source.py", "statement_source_course.py",
                         "statement_source_transfer.py", "statement_source_train.py")
        },
        progress=[],
    )
    start = time.monotonic()
    total = good = count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        examples = [draw(rng) for _ in range(size)]
        if any(len(c.chain) > MAX_DEPTH for ex in examples for c in ex.claims):
            raise ValueError("training chain exceeds declared depth")
        loss, hits, n = objective(net, examples)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sch.step()
        total += loss.item()
        good += hits
        count += n
        if step == 1 or step % 250 == 0 or step == steps:
            row = dict(
                step=step, seconds=round(time.monotonic()-start, 2),
                loss_sum=round(total, 3), train_anchor_hits=good, anchors=count,
            )
            print(row, flush=True)
            info["progress"].append(row)
            total = good = count = 0
    save(net, path, threshold)
    info["sha256"] = digest(path)
    report = ROOT / "results" / (name + "_train.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--seed", type=int, default=917343)
    p.add_argument("--name", default=CHECKPOINT.stem)
    p.add_argument("--rate", type=float, default=0.0025)
    p.add_argument("--threshold", type=float, default=0.48)
    torch.set_num_interop_threads(1)
    train(**vars(p.parse_args()))

