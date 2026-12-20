"""Continual training on partial, stale and longer chains with contrastive supervision."""

import json
import random
import time
from dataclasses import asdict

import torch

from .concept_model import ConceptNatlife
from .concept_train import (
    CONFIG,
    MOODS,
    ROOT,
    Sample,
    batch,
    diverse,
    objective,
    tokens,
)
from .continual import digest
from .turn_curriculum import BOXES, ITEMS, PLACES, natural_sample


def depth_case(rng, n):
    kind = rng.choice(["stale", "stale", "missing", "lost", "three", "three", "conditional", "two"])
    x, y = rng.sample(BOXES, 2)
    thing = rng.choice([word for word in ITEMS if len(tokens(word)) == 1])
    room, other = rng.sample(PLACES, 2)

    def relation(a, b):
        return rng.choice(
            ("{}放在{}。", "{}装在{}里。", "把{}放到{}。", "{}收进{}。", "{}在{}里面。")
        ).format(a, b)

    links = [("item", relation(thing, x)), ("container", relation(x, room))]
    if kind == "three":
        links = [
            ("item", relation(thing, x)),
            ("container", relation(x, y)),
            ("outer", relation(y, room)),
        ]
    if kind == "missing":
        links.pop(0)
    available = [v for v in ITEMS + BOXES + PLACES if v not in (x, y, room, other, thing)]
    for i in range(n - len(links) - 1):
        a, b = rng.sample(available, 2)
        links.append(("noise", relation(a, b)))
    rng.shuffle(links)
    if kind == "conditional":
        links.append(
            (
                "pretend",
                rng.choice(("假如{}在{}。", "如果{}放在{}呢？", "假设把{}放在{}。")).format(x, other),
            )
        )
    elif kind == "lost":
        links.append(
            (
                "removed",
                rng.choice(("后来我把{}拿走了。", "我取出了{}。", "现在{}不在原处了。")).format(thing),
            )
        )
    else:
        pos = 0 if kind == "stale" else len(links) - rng.randint(0, 2)
        links.insert(
            pos,
            (
                "mention",
                rng.choice(("现在说说{}。", "再说说{}。", "我指的是{}。", "接下来聊{}。")).format(thing),
            ),
        )
    implicit = kind == "stale" or (kind in ("three", "two") and rng.random() < 0.45)
    query = ("它" if implicit else thing) + rng.choice(
        ("在哪个房间？", "最后在哪个房间里？", "最终在哪个房间？")
    )
    order = [tag for tag, _ in links]
    empty = kind in ("lost", "missing", "stale")
    focus = order.index("mention") if implicit and not empty else n
    return Sample(
        [t for _, t in links],
        query,
        "问" if empty else room,
        n if kind in ("missing", "stale") else -100 if kind == "lost" else order.index("item"),
        -100 if empty else order.index("container"),
        focus if implicit else -100,
        (implicit, True, False),
        kind,
        order.index("outer") if kind == "three" else -100,
    )


def train(steps=1800):
    torch.set_num_threads(4)
    torch.manual_seed(181)
    rng = random.Random(181)
    parent = ROOT / "adapters" / "n1_dialogue.pt"
    path = ROOT / "adapters" / "n1_depth.pt"
    model = ConceptNatlife(CONFIG, log_age=True, lexical=True, adaptive=True)
    missing, extra = model.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["model"], strict=False
    )
    assert not extra and missing and all(k.startswith("support.") for k in missing)
    model.tok_emb.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.support.parameters(), lr=0.005),
            dict(
                params=[
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith("support.") and p.requires_grad
                ],
                lr=0.00032,
            ),
        ]
    )
    start = time.perf_counter()
    log = []
    for step in range(1, steps + 1):
        n = rng.choice([8, 9, 12, 16, 28])
        samples = [
            depth_case(rng, n)
            if i < 10
            else diverse(rng, n - 8)
            if i < 17
            else natural_sample(rng, n, Sample, MOODS, tokens, True)
            for i in range(24)
        ]
        x, l, q, ql = batch(samples)
        out = model(q, ql, memory=model.remember(x, l))
        loss, acc = objective(out, samples)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 4),
                accuracy=round(float(acc), 3),
                elapsed=round(time.perf_counter() - start, 2),
            )
            log.append(row)
            print(row, flush=True)
    torch.save(
        dict(
            config=asdict(CONFIG),
            model=model.state_dict(),
            mixed=True,
            natural=True,
            adaptive=True,
            steps=steps,
            seed=181,
        ),
        path,
    )
    report = dict(
        sha256=digest(path),
        parent_sha256=digest(parent),
        steps=steps,
        rows=steps * 24,
        seed=181,
        parameters=model.total_parameter_count(),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        log=log,
    )
    (ROOT / "results" / "train_n1_depth.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
