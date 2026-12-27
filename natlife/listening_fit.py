"""Train the story listener. Keep teacher serials together, fit on train only."""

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
from .listening import ASK, CUES, EFFORT, SCHEMA, Link, ListenEncoder, Listener
from .listening_contrast import contrast
from .listening_course import emit, histories, labels, norm, read_pairs, split
from .quantity_net import code

MATERIALS = (
    "listening_contrast.py",
    "listening.py",
    "listening_course.py",
    "listening_teacher.py",
    "listening_fit.py",
    "quantity_net.py",
    "verbatim.py",
    "timeline.py",
)
NAME = "n1_listen_"
BALANCE = (
    *CUES,
    *ASK,
    *EFFORT,
    "hold",
    "hold",
    "other",
    "other",
    "other",
    "other",
    "other",
    "other",
    "cancel",
    "shift",
)


def teacher(start, stop, seed, through):
    groups = {p: [] for p in ("fit", "dev", "test")}
    sig = sha256()
    for i, record in read_pairs(start, stop, seed, through):
        k = split(i, seed)
        groups["test" if k == 0 else "dev" if k == 1 else "fit"].append((i, record))
        sig.update(json.dumps((i, record), ensure_ascii=False).encode())
    reserved = {norm(s) for key in ("test", "dev") for _, p in groups[key] for s in p[:6]}
    train = []
    for i, p in groups["fit"]:
        lines = labels(i, seed, p)
        # Remove colliding surfaces individually. Only direct event/intent
        # supervision is used here; language training requires intact pairs.
        train.extend(x for x in lines if norm(x.text) not in reserved)
    if not train:
        raise ValueError("empty teacher training fold")
    return (
        train,
        reserved,
        dict(
            start=start,
            stop=stop,
            seed=seed,
            through=through,
            pairs={k: len(v) for k, v in groups.items()},
            targets=len(train),
            held_surfaces=len(reserved),
            sha256=sig.hexdigest(),
        ),
    )


def teach_links(net, rng, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    batch = 64
    for pos in range(1, steps + 1):
        data = histories(rng, batch)
        x, p, y = (torch.tensor(v) for v in zip(*data, strict=True))
        prob = F.one_hot(x.clamp_min(0), len(CUES)).float()
        # Include diffuse and competing probabilities rather than perfect tags.
        noise = torch.rand_like(prob).pow(7)
        noise = noise / noise.sum(-1, keepdim=True)
        amount = torch.rand(*x.shape, 1) * 0.36
        prob = ((1 - amount) * prob + amount * noise) * x.ge(0).unsqueeze(2)
        out, action = net(prob)
        loss = F.cross_entropy(out.flatten(0, 1), p.flatten()) + F.cross_entropy(action, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if not pos % 400:
            print("links", pos, round(float(loss.detach()), 5), flush=True)


def batches(rng, steps, width, fitted, reserved):
    for _ in range(steps):
        block = []
        if fitted:
            block.extend(rng.choices(fitted, k=width // 3))
        while len(block) < width:
            row = contrast(rng) if rng.random() < 0.43 else emit(rng, rng.choice(BALANCE))
            if len(row.text) <= 94 and norm(row.text) not in reserved:
                block.append(row)
        yield block


def signature(h, rows):
    for ex in rows:
        h.update(
            (
                json.dumps((ex.text, ex.label, ex.start, ex.stop, ex.supervise), ensure_ascii=False)
                + "\n"
            ).encode()
        )


def event_loss(net, block):
    actual = torch.tensor([CUES.index(x.label) for x in block])
    bounds = torch.tensor([(x.start, x.stop) if x.supervise else (-100, -100) for x in block])
    logits, ptr = net(*code([x.text for x in block]))
    point = F.cross_entropy(ptr.flatten(0, 1), bounds.flatten(), reduction="none").reshape_as(bounds)
    return (
        F.cross_entropy(logits, actual, label_smoothing=0.008)
        + (point * torch.where(bounds > 0, 3.0, 0.24)).mean()
    )


def train(tag, seed, steps, width, parent, start, stop, through, corpus):
    if not tag.isalnum() or (parent and not parent.isalnum()) or steps <= 0 or width < 6:
        raise ValueError("bad fit")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    name = NAME + tag
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    src = {p: digest(ROOT / p) for p in MATERIALS}
    fitted, reserved, data = teacher(start, stop, corpus, through) if stop else ([], set(), {})
    if parent:
        parent_name = NAME + parent
        prior = Listener.load(parent_name)
        net, link = prior.reader.train(), prior.link.eval()
        base = digest(ROOT / "adapters" / (parent_name + ".pt"))
        parent_report = json.loads(
            (ROOT / "results" / ("train_" + parent_name + ".json")).read_text("utf8")
        )
        if parent_report["sha256"] != base or parent_report["teacher"]:
            raise ValueError("expected the original procedural reader")
        lsteps = 0
    else:
        net, link = ListenEncoder.start(), Link()
        base = digest(ROOT / "adapters" / "n1_sprout_clues.pt")
        lsteps = 1600
    net.words.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, weight_decay=0.009)
    start_time = monotonic()
    if lsteps:
        teach_links(link, Random(seed + 9), lsteps)
    counts = Counter()
    history = []
    h = sha256()
    for pos, block in enumerate(batches(Random(seed), steps, width, fitted, reserved), 1):
        counts.update(x.label for x in block)
        signature(h, block)
        peak = 0.00053 if parent else 0.0017
        opt.param_groups[0]["lr"] = (0.00006 + peak * 0.5 * (1 + math.cos(math.pi * pos / steps))) * min(
            1, 0.33 + pos / 85
        )
        opt.zero_grad(set_to_none=True)
        loss = event_loss(net, block)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if pos % 300 == 0 or pos == steps:
            item = dict(
                step=pos, loss=round(float(loss.detach()), 5), seconds=round(monotonic() - start_time, 2)
            )
            history.append(item)
            print(name, item, flush=True)
    if any(digest(ROOT / p) != v for p, v in src.items()):
        raise ValueError("source drift")
    with path.open("xb") as f:
        torch.save(
            dict(
                reader=net.state_dict(),
                link=link.state_dict(),
                schema=SCHEMA,
                history_sha256=h.hexdigest(),
            ),
            f,
        )
    meta = dict(
        checkpoint=path.name,
        sha256=digest(path),
        tag=tag,
        seed=seed,
        steps=steps,
        width=width,
        link_steps=lsteps,
        parent=parent,
        parent_sha256=base,
        teacher=data,
        sources=src,
        history=history,
        row_sha256=h.hexdigest(),
        counts=counts,
        parameters=sum(p.numel() for p in params) + sum(p.numel() for p in link.parameters() if lsteps),
        scope="Synthetic single-event labels and evidence attention. No dialogue accuracy implied.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--seed", type=int, default=734115)
    cli.add_argument("--width", type=int, default=32)
    cli.add_argument("--steps", type=int, default=3900)
    cli.add_argument("--parent", default="")
    cli.add_argument("--start", type=int, default=24)
    cli.add_argument("--stop", type=int, default=0)
    cli.add_argument("--through", type=int, default=0)
    cli.add_argument("--corpus", type=int, default=936021)
    train(**vars(cli.parse_args()))
