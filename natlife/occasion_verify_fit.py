"""Train and independently fingerprint an optional episodic verification head."""

import argparse
import json
import random
from collections import Counter
from hashlib import sha256
from time import monotonic
from unicodedata import normalize

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .occasion_verify_lessons import sample
from .occasion_verify_model import ACTS, LIMIT, NAME, SCHEMA, Verifier, encode

# Reserved development lines are excluded even modulo punctuation.
RESERVED = frozenset(bytes.fromhex(v) for v in (
    "74fecbcf5e72502f2e78d995aaeed08226a399960e3386ec87a4bb2004b4ebd3",
    "29bc4d3d500fe355ed1ce6b687efb62f241ff4cb0cd2bab7c6c52df2540e316c",
    "59e08bc2b10514d8a83956ae5cb3ce319fc89419a1bdf1ae18287a70a765ccca",
))


def signature(text):
    compact = "".join(c for c in normalize("NFKC", text.lower()) if c.isalnum())
    return sha256(compact.encode()).digest()


def batch(r, size, seen, holdout):
    data = []
    while len(data) < size:
        text, y, tags = sample(r)
        if not 1 <= len(text) <= LIMIT:
            continue
        key = signature(text)
        if key in RESERVED or key in holdout:
            continue
        seen.add(key)
        data.append((text, y, tags))
    lines, labels, tags = zip(*data, strict=True)
    x = encode(lines)
    m = torch.tensor([[-100, *s, *([-100] * (x.size(1) - len(s) - 1))] for s in tags])
    return x, torch.tensor(labels), m


@torch.inference_mode()
def assess(net, dev):
    net.eval()
    scores = Counter()
    for x, y, m in dev:
        *heads, tags = net(x)
        pred = torch.stack([v.argmax(-1) for v in heads], 1)
        precise = (tags.argmax(-1).eq(m) | m.eq(-100)).all(1)
        good = pred.eq(y)
        negative = y[:, 0] < 2
        scores.update(
            total=len(m), rejected=int(negative.sum()),
            false_recall=int((negative & (pred[:, 0] >= 2)).sum()),
            acts=int(good[:, 0].sum()), targets=int(good[:, 1].sum()),
            polarity=int(good[:, 2].sum()), scopes=int(good[:, 3].sum()),
            spans=int(precise.sum()), exact=int((precise & good.all(1)).sum()),
        )
    net.train()
    return dict(scores)


def train(name=NAME, seed=501319, steps=5400, size=84):
    if not name.startswith("occasion_verify") or not name.replace("_", "").isalnum():
        raise ValueError("invalid checkpoint name")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    path = ROOT / "adapters" / (name + ".pt")
    out = ROOT / "results" / (name + "_train.json")
    if path.exists() or out.exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    sources = {k: digest(ROOT / k) for k in (
        "occasion_verify_fit.py", "occasion_verify_model.py", "occasion_verify_lessons.py",
        "occasion_hint.py", "occasion_model.py",
    )}
    started = monotonic()
    seen, reserved = set(), set()
    dev = [batch(rng, 96, reserved, reserved) for _ in range(32)]
    net = Verifier().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0028, weight_decay=0.008, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    history, counts = [], Counter()
    print("CPU", torch.get_num_threads(), "parameters", sum(p.numel() for p in net.parameters()), flush=True)
    for step in range(1, steps + 1):
        x, y, m = batch(rng, size, seen, reserved)
        counts.update(ACTS[i] for i in y[:, 0].tolist())
        dropout = (torch.rand(x.shape) < (0.015 if step < steps * 0.74 else 0.003)) & x.gt(3)
        *heads, tags = net(x.masked_fill(dropout, 3))
        loss = sum(w * F.cross_entropy(h, y[:, j]) for j, (w, h) in enumerate(
            zip((1.8, 1.4, 0.8, 1.1, 1., 1., 1., 0.85), heads, strict=True)
        )) + 4.0 * F.cross_entropy(tags.transpose(1, 2), m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 450 == 0 or step == steps:
            row = dict(step=step, seconds=round(monotonic()-started, 1),
                       loss=round(float(loss.detach()), 5), **assess(net, dev))
            print(row, flush=True)
            history.append(row)
    if sources != {k: digest(ROOT / k) for k in sources}:
        raise ValueError("training inputs changed")
    if seen & (reserved | RESERVED):
        raise RuntimeError("overlap")
    hashes = bytearray(b"".join(sorted(seen)))
    info = dict(
        name=name, seed=seed, steps=steps, batch=size, cpu_threads=torch.get_num_threads(),
        parameters=sum(p.numel() for p in net.parameters()), draws=steps*size, unique=len(seen),
        scope="Synthetic single turns, fresh initialization, normalized development strings withheld. "
              "Validation and training share generators. Joint accuracy includes every tag and class.",
        validation=len(reserved), excluded=len(RESERVED), overlap=0, actions=dict(counts),
        ledger=sha256(hashes).hexdigest(), history=history, sources=sources,
    )
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict(), meta=info,
                        hashes=torch.frombuffer(hashes, dtype=torch.uint8).view(-1, 32)), f)
    with out.open("x", encoding="utf8") as f:
        json.dump(dict(info, sha256=digest(path)), f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=NAME)
    p.add_argument("--steps", type=int, default=5400)
    p.add_argument("--size", type=int, default=84)
    p.add_argument("--seed", type=int, default=501319)
    train(**vars(p.parse_args()))
