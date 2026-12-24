"""Calibrate directional contrasts without changing the speech head."""

import json
from collections import defaultdict
from random import Random

import torch
from torch.nn import functional as F

from .word_gesture_fit import (
    CONDITIONS,
    LIMIT,
    ROOT,
    SCHEMA,
    SOCIAL_DEV,
    TASK_DEV,
    Gesture,
    acts,
    all_examples,
    config,
    develop,
    digest,
    examples,
    exchange_held,
    held,
    label,
    normalize,
    pack,
    probes,
    prompts,
    signature,
)
from .word_gesture_fit import NAME as PARENT
from .word_gesture_more import more

NAME = "n1_word_gesture_v2"


def table(seed=18610):
    r = Random(seed)
    exclude = {
        normalize(t)
        for t, *_ in [
            *held(),
            *acts(),
            *examples(),
            *all_examples(),
            *probes(),
            *prompts(),
            *exchange_held(),
        ]
    }
    exclude.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    pairs = {}
    for _ in range(1490):
        for text, key in more(r):
            h = normalize(text)
            if not h or h in exclude or len(text) > LIMIT:
                continue
            if h in pairs and pairs[h][1] != key:
                exclude.add(h)
                pairs.pop(h)
                continue
            pairs[h] = text, key
    groups = defaultdict(list)
    for t, k in pairs.values():
        g = (
            "none"
            if k == "none"
            else "read"
            if k.startswith("recall")
            else "stop"
            if k == "stop"
            else "switch"
            if k.startswith("turn_") or k == "reverse"
            else "act"
        )
        ids = {r.randrange(1, len(CONDITIONS))}
        if r.random() < 0.17:
            ids.add(0)
        if r.random() < 0.32:
            ids.add(1)
        if g == "switch":
            ids.update(r.sample(range(2, len(CONDITIONS)), 4))
        for i in sorted(ids):
            y = label(k, CONDITIONS[i])
            groups[g].append((t, i, *[col.index(v) for col, v in zip(SCHEMA, y, strict=True)]))
    return groups


def train(seed=18610, steps=1580):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dest = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dest.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    src = ROOT / "adapters" / (PARENT + ".pt")
    if cfg["sha256"] != digest(src):
        raise RuntimeError("parent drift")
    obj = Gesture.load(PARENT)
    m = obj.net
    groups = table(seed)
    rows = []
    regions = []
    for k, n in dict(none=49, act=36, read=20, stop=14, switch=20).items():
        region = groups[k]
        regions.append((len(rows), len(rows) + len(region), n))
        rows.extend(region)
    x, o, c, y = pack(rows)
    print(len(rows), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.000515, weight_decay=0.008)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000027)
    m.train()
    for step in range(1, steps + 1):
        j = torch.cat([torch.randint(a, b, (n,)) for a, b, n in regions])
        w = int(x[j].ne(0).sum(1).max())
        outs = m(x[j, :w], o[j, :w], c[j])
        loss = 0.0
        for v, t in zip(outs, y[j].T, strict=True):
            pos = v.gather(1, t[:, None])[:, 0]
            alt = v.masked_fill(F.one_hot(t, v.shape[1]).bool(), -1e4).amax(1)
            loss = loss + F.cross_entropy(v, t) + 0.078 * (5.0 + alt - pos).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if step % 400 == 0:
            print(step, float(loss.detach()), flush=True)
    data = torch.load(src, map_location="cpu", weights_only=True)
    data["net"] = m.eval().state_dict()
    with ck.open("xb") as f:
        torch.save(data, f)
    result = develop(Gesture.load(NAME).net)
    print(result["right"], result["n"], result["failed"], flush=True)
    report = dict(
        seed=seed,
        steps=steps,
        training=len(rows),
        counts={k: len(v) for k, v in groups.items()},
        params=cfg["params"],
        voice=cfg["voice"],
        sha256=digest(ck),
        parent=cfg["sha256"],
        inputs=signature(rows),
        sources={
            **cfg["sources"],
            **{s: digest(ROOT / s) for s in ("word_gesture_more.py", "word_gesture_refine.py")},
        },
        development=result,
        scope="Fixed v1 development expressions excluded by normalization. New synthetic contrasts were informed by those errors. Repeated contexts are correlated. v1 voice is frozen.",
    )
    with dest.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    train()
