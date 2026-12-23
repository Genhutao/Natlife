"""Jointly teach scope, answer constraints and character aligned arithmetic actions."""

import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .expression import FORMS, INTENTS, NAME, SCHEMA, TAGS, Reader, encode
from .expression_lessons import draw


def pack(rows):
    x = encode([row[0] for row in rows])
    a = torch.tensor([INTENTS.index(row[1]) for row in rows])
    b = torch.tensor([FORMS.index(row[2]) for row in rows])
    tags = {c: i for i, c in enumerate(TAGS)}
    y = torch.tensor([[tags[t] for t in row[3]] + [-1] * (x.shape[1] - len(row[0])) for row in rows])
    return x, a, b, y


def run(
    name=NAME,
    seed=278029,
    steps=4300,
    draw_sample=draw,
    parent=None,
    count=127000,
    rate=0.0028,
    source=(),
):
    dst = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    r = Random(seed)
    rows = {}
    for i in range(count):
        row = draw_sample(r)
        rows[row[0]] = row
    rows = list(rows.values())
    r.shuffle(rows)
    n = 2048
    test = pack(rows[:n])
    train = sorted(rows[n:], key=lambda k: len(k[0]))
    x, a, b, y = pack(train)
    net = (Reader.load(parent) if parent else Reader()).train()
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 24)
    start = monotonic()
    print(len(rows) - n, flush=True)
    logs = []
    for i in range(1, steps + 1):
        lo = r.randint(0, len(train) - 512)
        if r.random() < 0.2:
            lo = r.choice([0, len(train) - 512])
        idx = lo + torch.randint(512, (72,))
        w = int(x[lo + 511].ne(0).sum())
        acts, formats, tags = net(x[idx, :w])
        mask = (a[idx] == 1) | (a[idx] == 2)
        act_loss = F.cross_entropy(acts, a[idx])
        style_loss = F.cross_entropy(formats, b[idx])
        token_loss = F.cross_entropy(tags, y[idx, :w], ignore_index=-1, reduction="none")
        tag_loss = ((token_loss.sum(1) / x[idx, :w].ne(0).sum(1)) * (0.09 + 0.91 * mask.float())).mean()
        loss = act_loss + 0.7 * style_loss + 2.7 * tag_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if i % 430 == 0 or i == steps:
            net.eval()
            with torch.no_grad():
                vx, va, vb, vy = test
                ans = [net(g) for g in vx.split(256)]
                ac, fmt, tag = [torch.cat(g).argmax(1) for g in zip(*ans)]
                num = (va == 1) | (va == 2)
                ok = (ac == va) & (fmt == vb) & (~num | ((tag == vy) | (vy < 0)).all(1))
                row = dict(
                    step=i,
                    loss=round(float(loss.detach()), 5),
                    all=int(ok.sum()),
                    actions=int((ac == va).sum()),
                    math=int(num.sum()),
                    exact_math=int((ok & num).sum()),
                    overreach=int(((ac == 1) | (ac == 2))[~num].sum()),
                    seconds=round(monotonic() - start, 1),
                )
                print(row, flush=True)
                logs.append(row)
            net.train()
    with dst.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=SCHEMA), f)
    meta = dict(
        steps=steps,
        seed=seed,
        rate=rate,
        draws=count,
        training=len(train),
        valid=n,
        logs=logs,
        params=sum(p.numel() for p in net.parameters()),
        sha256=digest(dst),
        source={
            x: digest(ROOT / (x + ".py"))
            for x in ("expression", "expression_fit", "expression_lessons", *source)
        },
    )
    if parent:
        meta["parent"] = digest(ROOT / "adapters" / (parent + ".pt"))
    report.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
