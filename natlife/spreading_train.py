"""Train a multi-label read without names, user turns, or fixed worlds."""

import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .spreading import MOVES, Q, R, Spread


def samples(n):
    q = torch.randint(Q, (n,))
    r = torch.randint(R, (n,))
    impact = torch.rand(n)
    age = torch.randint(0, 32, (n,)).float()
    old, new = torch.rand(2, n) < 0.38
    follow = (
        ((q <= 1) & ((r == 0) | (r == 2))) | ((q == 2) & (r == 0)) | (((q == 4) | (q == 5)) & (r == 3))
    )
    answer = r == torch.tensor([1, 1, 2, 3, 4, 5, 0])[q]
    revised = torch.where(q == 1, old, new) & (follow | answer)
    y = torch.where(revised, 4, torch.where(answer, 3, torch.where(follow, 2, 1)))
    y = torch.where(age > 4 + 22 * impact, 0, y)
    features = (F.one_hot(q, Q).float(), F.one_hot(r, R).float(), age, impact, old.float(), new.float())
    return features, y


def train():
    seed = 772231
    steps = 6900
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Spread()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00022)
    start = time.monotonic()
    stats = dict(seed=seed, steps=steps, batch=512, source=digest(Path(__file__)), log=[])
    for i in range(1, steps + 1):
        x, y = samples(512)
        logits = net(*x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 1000 == 0:
            entry = dict(step=i, loss=round(loss.item(), 6), seconds=round(time.monotonic() - start, 2))
            print(entry, flush=True)
            stats["log"].append(entry)
    with torch.no_grad():
        batch, y = samples(65536)
        correct = int((net(*batch).argmax(-1) == y).sum())
    path = ROOT / "adapters/n1_spread.pt"
    torch.save(dict(model=net.state_dict(), labels=MOVES), path)
    stats.update(sha256=digest(path), correct=correct, total=len(y))
    print(correct, len(y), flush=True)
    (ROOT / "results/train_n1_spread.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
