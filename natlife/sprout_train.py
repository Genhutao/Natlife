"""Fine-tune the existing N1 reader on broader sentence-level observation contrasts.

Each run is deterministic on CPU. Loading for inference still requires only GrowthEncoder.
"""

import argparse
import json
import time
from random import Random

import torch
from torch.nn import functional as F

from . import sprout_lessons
from .concept_train import ROOT
from .continual import digest
from .growth_language import LABELS, WIDTH, GrowthEncoder
from .timeline import batch_text, symbols


def prepare(rows):
    ids, lens = batch_text([x[0] for x in rows])
    y = torch.tensor([LABELS.index(x[1]) for x in rows])
    tags = torch.zeros((*ids.shape, 2))
    heat = torch.tensor([x[3] for x in rows], dtype=torch.float)
    for i, (text, _, segments, _) in enumerate(rows):
        for channel, span in enumerate(segments):
            if span:
                a, b = span
                first = 1 + len(tuple(symbols(text[:a])))
                count = len(tuple(symbols(text[a:b])))
                if not 0 < count <= WIDTH:
                    raise ValueError((text, span))
                tags[i, first : first + count, channel] = 1.0
    return ids, lens, y, tags, heat


def objective(net, batch):
    ids, lens, y, gold, heat = prepare(batch)
    mask = ids.ge(8)
    positive = gold.any(-1)
    # Leave a fraction of complete examples unchanged. Context masking is kept
    # small since one erased negation can reverse the observation.
    jitter = torch.rand(ids.shape)
    change = (jitter < 0.12) & positive & (torch.rand(len(ids), 1) < 0.75)
    ids = torch.where(change, torch.randint(264, 21256, ids.shape), ids)
    ids = ids.masked_fill((~positive) & mask & (jitter < 0.004), 3)
    classes, scores, important, aux = net(ids, lens)
    ce = F.cross_entropy(classes, y, label_smoothing=0.018)
    bce = F.binary_cross_entropy_with_logits(important, heat)
    word = F.binary_cross_entropy_with_logits(scores[mask], gold[mask], pos_weight=gold.new_tensor(3.0))
    # Compete exact mention boundaries with overlapping spans, e.g. 这个蓝盒 vs 蓝盒.
    # Include a null choice so turns with zero mentions penalize spurious positive labels.
    chunks = F.pad(scores.transpose(1, 2), (0, WIDTH - 1), value=-100.0).unfold(2, WIDTH, 1)
    totals = chunks.cumsum(-1).flatten(2)
    choices = F.pad(totals, (1, 0), value=0.0)
    lengths = gold.sum(1).long()
    target = (gold.argmax(1) * WIDTH + lengths).masked_fill(lengths == 0, 0)
    loc = F.cross_entropy(choices.flatten(0, 1), target.flatten())
    loss = ce + 0.27 * bce + 0.63 * word + 0.40 * loc + 0.003 * aux
    with torch.no_grad():
        exact = (classes.argmax(-1) == y) & (choices.argmax(-1) == target).all(1)
    return loss, exact


def train(
    *,
    steps=8200,
    seed=581436,
    base="n1_growth",
    name="n1_sprout",
    data=sprout_lessons,
    rate=0.00043,
    stable_addresses=False,
):
    if not name.startswith("n1_sprout") or not name.replace("_", "").isalnum() or name == base:
        raise ValueError("use a distinct n1_sprout checkpoint")
    rng = Random(seed)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net = GrowthEncoder.load(base).train()
    if stable_addresses:
        # Personal rows use the parent token directions, including after a reader upgrade.
        net.tok_emb.requires_grad_(False)
    params = [v for v in net.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000022)
    report = dict(
        parent=base,
        stable_addresses=stable_addresses,
        parent_sha256=digest(ROOT / "adapters" / (base + ".pt")),
        steps=steps,
        seed=seed,
        rate=rate,
        batch=32,
        parameters=sum(t.numel() for t in params),
        sources={
            n: digest(ROOT / n)
            for n in sorted(
                {
                    "growth_language.py",
                    "growth_lessons.py",
                    "sprout_lessons.py",
                    "sprout_train.py",
                    data.__name__.split(".")[-1] + ".py",
                }
            )
        },
        log=[],
    )
    path = ROOT / "adapters" / (name + ".pt")
    tmp = path.with_suffix(".pending")
    start = time.monotonic()
    exact = count = 0
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        rows = [data.sample(rng) for _ in range(32)]
        loss, right = objective(net, rows)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.35, error_if_nonfinite=True)
        opt.step()
        sch.step()
        exact += int(right.sum())
        count += len(rows)
        if step == 1 or step % 400 == 0 or step == steps:
            row = dict(
                step=step,
                elapsed=round(time.monotonic() - start, 2),
                loss=round(float(loss.detach()), 6),
                exact=exact,
                count=count,
            )
            print(row, flush=True)
            report["log"].append(row)
            exact = count = 0
    torch.save(dict(model=net.state_dict(), labels=LABELS), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8200)
    parser.add_argument("--seed", type=int, default=581436)
    parser.add_argument("--name", default="n1_sprout")
    train(**vars(parser.parse_args()))
