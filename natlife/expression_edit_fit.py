"""Train a small CPU editor entirely on synthetic, span-supervised examples."""

import argparse
import hashlib
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .expression import token
from .expression_edit import ACTIONS, ATTITUDES, NAME, SCHEMA, TAGS, Editor
from .expression_edit_lessons import sample


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(net, rows):
    x = net.encode([r[0] for r in rows])
    a = torch.tensor([ACTIONS.index(r[1]) for r in rows])
    b = torch.tensor([ATTITUDES.index(r[2]) for r in rows])
    ids = {name: i for i, name in enumerate(TAGS)}
    y = torch.tensor([[ids[tag] for tag in r[3]] + [-1] * (x.size(1) - len(r[0])) for r in rows])
    return x, a, b, y


@torch.inference_mode()
def assess(net, valid):
    net.eval()
    x, a, b, y = valid
    scores = [torch.cat(parts) for parts in zip(*(net(t) for t in x.split(128)))]
    act, stance, slots = [s.argmax(1) for s in scores]
    aligned = ((slots == y) | (y < 0)).all(1)
    ok = (act == a) & ((a == 0) | ((stance == b) & aligned))
    accepted = (act != 0) & (scores[0].softmax(1).amax(1) >= 0.97)
    net.train()
    return dict(
        exact=int(ok.sum()), intent=int((act == a).sum()), actions=int((a != 0).sum()),
        aligned=int((aligned & (a != 0)).sum()), false_accepts=int((accepted & (a == 0)).sum()),
    )


def train(name=NAME, seed=791358, steps=2050):
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(name)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    start = monotonic()
    # Deduplicate and separate the splits in the model's input space, including
    # collisions introduced by the magnitude-independent digit embeddings.
    rows = {}
    while len(rows) < 37536:
        item = sample(rng)
        rows[tuple(map(token, item[0]))] = item
    samples = list(rows.values())
    del rows
    rng.shuffle(samples)
    count = 1536
    examples = sorted(samples[count:], key=lambda row: len(row[0]))
    vocab = sorted({token(c) for row in examples for c in row[0]})
    net = Editor({v: i + 2 for i, v in enumerate(vocab)}).train()
    valid = pack(net, samples[:count])
    del samples
    x, a, b, y = pack(net, examples)
    del examples
    rate = 0.0038
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 20)
    logs = []
    for i in range(1, steps + 1):
        start_idx = rng.randint(0, len(x) - 768)
        if rng.random() < 0.16:
            start_idx = rng.choice((0, len(x) - 768))
        idx = start_idx + torch.randint(768, (64,))
        n = int(x[start_idx + 767].ne(0).sum())
        batch = x[idx, :n]
        noise = (torch.rand(batch.shape) < 0.013) & batch.ne(0)
        acts, attitudes, tags = net(batch.masked_fill(noise, 1))
        pos = a[idx].ne(0).float()
        loss_a = F.cross_entropy(acts, a[idx])
        loss_b = F.cross_entropy(attitudes, b[idx], reduction="none")
        tag_loss = F.cross_entropy(tags, y[idx, :n], ignore_index=-1, reduction="none")
        slot_loss = tag_loss.sum(1) / batch.ne(0).sum(1)
        loss = loss_a + (loss_b * pos).mean() + 3.3 * (slot_loss * (pos * 0.7 + 0.3)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 400 == 0 or i == steps:
            row = dict(
                step=i, loss=round(float(loss.detach()), 5), seconds=round(monotonic()-start, 1),
                **assess(net, valid),
            )
            print(row, flush=True)
            logs.append(row)
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=SCHEMA, vocab=net.vocab), f)
    info = dict(
        seed=seed, steps=steps, rate=rate, samples=len(x), validation=count, logs=logs,
        parameters=sum(p.numel() for p in net.parameters()), sha256=digest(dst),
        data="Generated locally with expression_edit_lessons. Disjoint encoded inputs.",
        source={s: digest(ROOT / (s + ".py")) for s in (
            "expression_edit", "expression_edit_lessons", "expression_edit_fit", "request_program"
        )},
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--name", default=NAME)
    cli.add_argument("--steps", default=2050, type=int)
    opts = cli.parse_args()
    train(opts.name, steps=opts.steps)

