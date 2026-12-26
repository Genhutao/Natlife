"""Train the optional local referent reader on synthetic data, with no profile access."""

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .referent_share import (
    ACT,
    CAP,
    FORMAT,
    NAME,
    ROOT,
    VOICE,
    Event,
    Mention,
    Pointer,
    Reader,
    Speller,
    batch,
    features,
    matrix,
)
from .referent_share_course import RESERVED, bindings, gold, sample, voices
from .role_goal_plan import vector


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def memory():
    try:
        import psutil
    except ImportError:
        return None
    return getattr(psutil.Process().memory_info(), "peak_pagefile", None)


def canon(x):
    return "".join(c for c in x if c.isalnum())


def pack(examples):
    x = batch([r.text for r in examples])
    targets = torch.tensor([gold(r) for r in examples])
    y = torch.tensor([r.tags + (-100,) * (x.shape[1] - len(r.tags)) for r in examples])
    return x, targets, y


def voice_fit():
    pairs = list(voices())
    X, Y = zip(*pairs, strict=True)
    vocab = ("", *sorted(set("".join(Y))))
    width = max(map(len, Y)) + 1
    x = vector(X, VOICE)
    y = torch.tensor([[vocab.index(c) for c in s] + [0] * (width - len(s)) for s in Y])
    net = Speller(VOICE, width, vocab)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for j in range(450):
        z = net(x)
        loss = F.cross_entropy(z.transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 20 == 0 and z.argmax(-1).eq(y).all() and loss.detach() < 0.0015:
            break
    assert all(net.spell(f) == line for f, line in pairs)
    return net, (width, vocab)


def pointer_fit(rng, steps=940):
    net = Pointer()
    opt = torch.optim.AdamW(net.parameters(), lr=0.019)
    for j in range(steps):
        data = [bindings(rng) for _ in range(60)]
        x, valid = matrix([features(q, rows) for q, rows, i in data])
        y = torch.tensor([i for q, rows, i in data])
        z = net(x, valid)
        loss = F.cross_entropy(z, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net


@torch.inference_mode()
def evaluate(reader, examples, rng):
    groups, exact, missing = Counter(), Counter(), Counter()
    failures = []
    for k in range(0, len(examples), 100):
        part = examples[k : k + 100]
        got = reader.parse([row.text for row in part])
        for ex, value in zip(part, got, strict=True):
            target = ex.value
            label = ACT[gold(ex)[0]]
            groups[label] += 1
            if label == "pass":
                target = None
            if isinstance(value, Event):
                value = replace(value, confidence=1.0)
            if value == target:
                exact[label] += 1
            elif not value:
                missing[label] += 1
            if value != target and len(failures) < 20:
                failures.append((ex.text, str(target), str(value)))
    p = Counter()
    for _ in range(2000):
        q, rows, target = bindings(rng, hold=True)
        pred = reader.point(q, rows)
        index = next((i for i, row in enumerate(rows) if row is pred.row), CAP)
        key = "null" if target == CAP else "read"
        p[key] += 1
        p[key + "_ok"] += int(index == target)
    return dict(
        exact=sum(exact.values()),
        total=sum(groups.values()),
        classes={k: dict(exact=exact[k], n=groups[k], rejected=missing[k]) for k in ACT},
        pointer=p,
        examples=failures,
    )


def train(name=NAME, steps=2200, seed=981671, draws=48):
    if not name.isidentifier() or steps < 1 or draws < 8:
        raise ValueError("invalid run")
    ckpt = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if report.exists() or ckpt.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng, blind = Random(seed), Random(seed ^ 813118)
    start = time.monotonic()
    withheld = [sample(blind, True, act) for act in ACT for _ in range(144)]
    exclude = {canon(row.text) for row in withheld} | {canon(x) for x in RESERVED}
    seen, counts = set(), Counter()
    net = Mention()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00035)
    tag_weight = torch.tensor([0.35, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    curve = []
    for j in range(1, steps + 1):
        rows = []
        while len(rows) < draws:
            data = sample(rng)
            key = canon(data.text)
            if key and key not in exclude:
                rows.append(data)
                counts[ACT[gold(data)[0]]] += 1
                seen.add(sha256(key.encode()).digest())
        x, y, tags = pack(rows)
        probability = torch.where((tags == 1) | (tags == 2) | (tags == 4) | (tags == 5), 0.28, 0.009)
        # The item suffix often separates food from a bag or a toy. Corrupt
        # arbitrary stems more heavily than final morphemes.
        endings = (tags == 2) & (F.pad(tags[:, 1:], (0, 1)) != 2)
        probability.masked_fill_(endings, 0.04)
        x.masked_fill_((x > 0) & (torch.rand(x.shape) < probability), 1)
        acts, n, order, roles = net(x)
        role_loss = F.cross_entropy(roles, tags, weight=tag_weight)
        loss = (
            F.cross_entropy(acts, y[:, 0], label_smoothing=0.004)
            + 0.60 * F.cross_entropy(n, y[:, 1])
            + 0.48 * F.cross_entropy(order, y[:, 2])
            + 2.2 * role_loss
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j == 1 or j % 250 == 0 or j == steps:
            curve.append(
                [j, round(float(loss.detach()), 4), round(time.monotonic() - start, 1), memory()]
            )
            print(curve[-1], flush=True)
    if any(sha256(key.encode()).digest() in seen for key in exclude):
        raise RuntimeError("overlap")
    pointer = pointer_fit(rng)
    voice, vocab = voice_fit()
    evaluation = evaluate(Reader(net, pointer, voice), withheld, blind)
    print({k: v for k, v in evaluation.items() if k != "examples"}, flush=True)
    with ckpt.open("xb") as f:
        torch.save(
            dict(
                format=FORMAT,
                reader=net.state_dict(),
                pointer=pointer.state_dict(),
                voice=voice.state_dict(),
                vocab=vocab,
            ),
            f,
        )
    stats = dict(
        name=name,
        seed=seed,
        steps=steps,
        batch=draws,
        torch_threads=torch.get_num_threads(),
        generated=counts,
        unique_normalized=len(seen),
        overlap=0,
        elapsed=round(time.monotonic() - start, 2),
        peak_commit_bytes=memory(),
        sha256=digest(ckpt),
        trace=curve,
        sources={
            p: digest(ROOT / p)
            for p in ("referent_share.py", "referent_share_course.py", Path(__file__).name)
        },
        parameters={
            k: sum(p.numel() for p in m.parameters())
            for k, m in (("reader", net), ("pointer", pointer), ("voice", voice))
        },
        evaluation=evaluation,
        scope="Synthetic supervision only. Names, roots, alternate forms and normalized strings held out. "
        "Pointer accuracy uses oracle event labels. Voice exactness is a fitting check. No browser runs.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(name, stats["elapsed"], stats["peak_commit_bytes"], flush=True)
    return stats


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--name", default=NAME)
    arg.add_argument("--steps", type=int, default=2200)
    arg.add_argument("--seed", type=int, default=981671)
    train(**vars(arg.parse_args()))
