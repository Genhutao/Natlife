"""Couple turn control and narrative reading on synthetic conversations."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .listening import ASK, CUES, EFFORT, EVENTS, MOOD, Listener
from .listening_contrast import contrast
from .listening_course import Example, emit, labels, norm, read_pairs, split
from .listening_fit import BALANCE, MATERIALS, NAME
from .listening_joint import JOINT, LABELS, SharedEncoder
from .listening_questions import guidance
from .listening_revision import correction_stream
from .quantity_net import code
from .voice_continuity import lesson
from .voice_return import Context
from .voice_return_data import synthetic
from .voice_return_eval import reserved_texts

FILES = (
    *MATERIALS,
    "listening_questions.py",
    "listening_revision.py",
    "listening_joint.py",
    "listening_joint_fit.py",
    "voice_return_eval.py",
    "voice_continuity.py",
    "voice_return_data.py",
)
PARENT = NAME + "balanced"


def archive(start, stop, seed, through):
    samples = []
    reserved = {norm(t) for t in reserved_texts()}
    sig = sha256()
    counts = Counter()
    for i, p in read_pairs(start, stop, seed, through):
        k = split(i, seed)
        sig.update((json.dumps((i, p), ensure_ascii=False) + "\n").encode())
        counts["test" if k == 0 else "dev" if k == 1 else "train"] += 1
        if k <= 1:
            reserved.update(norm(s) for s in p[:6])
            continue
        h, a, b, q = labels(i, seed, p)
        samples.extend(((h, "hold"), (a, "ordinary"), (b, "ordinary"), (q, "release")))
        for text in p[1:3]:
            samples.append((Example(text, "", supervise=False), "ordinary"))
    samples = [x for x in samples if norm(x[0].text) not in reserved]
    if not samples:
        raise ValueError("empty fold")
    return (
        samples,
        reserved,
        dict(
            start=start,
            stop=stop,
            seed=seed,
            through=through,
            pairs=counts,
            rows=len(samples),
            sha256=sig.hexdigest(),
        ),
    )


def mixed(rng):
    regular, start, end, _ = lesson(rng)
    yield Example(regular[0], "", supervise=False), "ordinary"
    yield Example(start[0], "hold"), "hold"
    yield Example(end[0], "", supervise=False), "release"
    for _ in range(4):
        text, mode, _ = synthetic(rng, Context())
        # Unrelated events leave control with the older multi-domain reader.
        cue = mode if mode in ("hold", "release") else "inherit"
        yield Example(text, "", supervise=False), cue


def stream(seed, width, samples, reserved):
    rng = Random(seed)
    more = guidance(seed + 81)
    revisions = correction_stream(seed + 111)
    while True:
        data = []
        trial = rng.choices(samples, k=width // 4) + list(mixed(rng))
        trial.extend(next(revisions) for _ in range(width // 7))
        for _ in range(width // 5):
            ex = next(more)
            trial.append(
                (ex, "release" if ex.label in ASK else "hold" if ex.label == "hold" else "ordinary")
            )
        while len(trial) < width + 4:
            ex = contrast(rng) if rng.random() < 0.44 else emit(rng, rng.choice(BALANCE))
            cue = "inherit"
            if ex.label in (*EVENTS, *EFFORT, *MOOD):
                cue = "ordinary"
            elif ex.label == "hold":
                cue = "hold"
            elif ex.label in ASK:
                cue = "release"
            trial.append((ex, cue))
        rng.shuffle(trial)
        for ex, cue in trial:
            if 0 < len(ex.text) <= 94 and norm(ex.text) not in reserved:
                data.append((ex, cue))
                if len(data) == width:
                    break
        if len(data) == width:
            yield data


def update(h, rows):
    for e, k in rows:
        h.update(
            (
                json.dumps([e.text, e.label, e.start, e.stop, e.supervise, k], ensure_ascii=False) + "\n"
            ).encode()
        )


def compute(net, rows):
    target = torch.tensor([CUES.index(e.label) if e.label else -100 for e, _ in rows])
    addresses = torch.tensor([(e.start, e.stop) if e.supervise else (-100, -100) for e, _ in rows])
    cues = torch.tensor([LABELS.index(k) for _, k in rows])
    x = code([e.text for e, _ in rows])
    word, ptr, control = net.joint(*x)
    bounds = F.cross_entropy(ptr.flatten(0, 1), addresses.flatten(), reduction="none").view_as(addresses)
    return (
        F.cross_entropy(word, target, label_smoothing=0.006)
        + 0.70 * F.cross_entropy(control, cues, label_smoothing=0.004)
        + (bounds * torch.where(addresses > 0, 3.0, 0.24)).mean()
    )


def train(tag, steps, start, stop, through, corpus, seed, width):
    if not tag.isalnum() or steps < 1 or width < 28:
        raise ValueError("joint options")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    name = NAME + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    src = {p: digest(ROOT / p) for p in FILES}
    parent = ROOT / "adapters" / (PARENT + ".pt")
    before = digest(parent)
    stage = Listener.load(PARENT)
    net = SharedEncoder.extend(stage.reader).train()
    net.words.requires_grad_(False)
    fitted, reserved, info = archive(start, stop, corpus, through)
    print(name, info, flush=True)
    examples = stream(seed, width, fitted, reserved)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0005, weight_decay=0.008)
    begin = monotonic()
    history = []
    h = sha256()
    counts = Counter()
    for i in range(1, steps + 1):
        block = next(examples)
        update(h, block)
        counts.update(k for _, k in block)
        opt.param_groups[0]["lr"] = (0.00006 + 0.00027 * (1 + math.cos(math.pi * i / steps))) * min(
            1.0, 0.33 + i / 80
        )
        opt.zero_grad(set_to_none=True)
        loss = compute(net, block)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 300 == 0 or i == steps:
            history.append(
                dict(step=i, loss=round(float(loss.detach()), 5), elapsed=round(monotonic() - begin, 2))
            )
            print(name, history[-1], flush=True)
    if before != digest(parent) or any(digest(ROOT / p) != v for p, v in src.items()):
        raise ValueError("source drift")
    with path.open("xb") as f:
        torch.save(
            dict(
                schema=JOINT,
                reader=net.state_dict(),
                link=stage.link.state_dict(),
                history_sha256=h.hexdigest(),
            ),
            f,
        )
    result = dict(
        checkpoint=path.name,
        sha256=digest(path),
        parent=PARENT,
        parent_sha256=before,
        tag=tag,
        seed=seed,
        width=width,
        steps=steps,
        teacher=info,
        sources=src,
        row_sha256=h.hexdigest(),
        history=history,
        timing=counts,
        parameters=sum(p.numel() for p in params),
        scope="One shared text encoder supervised for outcomes, intent and turn-taking. Frozen selection of past clues. No free-text score.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=930833)
    p.add_argument("--width", type=int, default=36)
    p.add_argument("--steps", type=int, default=2400)
    p.add_argument("--start", type=int, default=24)
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--through", type=int, required=True)
    p.add_argument("--corpus", type=int, default=936021)
    train(**vars(p.parse_args()))
