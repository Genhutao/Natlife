"""Train repeated actions, comparisons and operand queries in counterfactual contexts."""

import json
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .role_goal_plan import vector
from .word_episode import (
    LIMIT,
    NAME,
    PARENT,
    PHRASES,
    SCHEMA,
    Episode,
    Voice,
    inputs,
    target,
)
from .word_episode_cases import probes
from .word_episode_course import lessons, wording
from .word_focus_fit import (
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    all_examples,
    config,
    digest,
    examples,
    moments,
    normalize,
    prompts,
    signature,
    sounds,
)


def data(seed, n):
    dev = {normalize(t) for t, *_ in [*probes(), *examples(), *all_examples(), *prompts()]}
    dev.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    dev.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    blocked = set(dev)
    r = Random(seed)
    table = {}
    for _ in range(n):
        for text, k in lessons(r):
            key = normalize(text)
            if not key or key in blocked or not 0 < len(text) <= LIMIT:
                continue
            if key in table and table[key][1] != k:
                table.pop(key)
                blocked.add(key)
            else:
                table[key] = (text, k)
    p = [k for k in sorted(table) if table[k][1] != "none"]
    neg = [k for k in sorted(table) if table[k][1] == "none"]
    held = set(r.sample(p, 900) + r.sample(neg, 1500))
    pool = [[], []]
    val = []
    for key, (t, k) in table.items():
        # Pair the same utterance with and without grounding.
        if k in ("again", "more_two", "more_three"):
            ctx = [(s, r.randrange(2)) for s in (0, 1)]
        elif k in ("operands", "prior_task", "tasks", "withhold"):
            ctx = [(r.randrange(2), m) for m in (0, 1)]
        else:
            ctx = [(r.randrange(2), r.randrange(2))]
        for s, m in ctx:
            label = target(k, s, m)
            row = (t, s, m, *[axis.index(v) for axis, v in zip(SCHEMA, label, strict=True)])
            (val if key in held else pool[int(k == "none")]).append(row)
    if {normalize(t) for g in pool for t, *_ in g} & (dev | held):
        raise RuntimeError("leak")
    return *pool, val, len(blocked)


def pack(rows):
    x, o = inputs([r[0] for r in rows])
    y = torch.tensor([r[1:] for r in rows])
    return x, o, y[:, :2].float(), y[:, 2:]


@torch.inference_mode()
def score(m, pack):
    m.eval()
    x, o, c, y = pack
    right = []
    for i in range(0, len(x), 192):
        j = slice(i, i + 192)
        n = int(x[j].ne(0).sum(1).max())
        z = torch.stack([u.argmax(-1) for u in m(x[j, :n], o[j, :n], c[j])], -1)
        right.append(z.eq(y[j]).all(1))
    return dict(total=len(x), correct=int(torch.cat(right).sum()))


def phrases():
    d = wording()
    if set(d) != set(PHRASES[0]):
        raise RuntimeError("vocab")
    rows = list(product(*PHRASES))
    targets = [d[k][PHRASES[1].index(v)] for k, v in rows]
    x = vector(rows, PHRASES)
    letters = ("", *sorted(set("".join(targets))))
    n = max(map(len, targets)) + 1
    y = torch.tensor([[letters.index(c) for c in t] + [0] * (n - len(t)) for t in targets])
    voice = Voice(PHRASES, n, letters)
    opt = torch.optim.AdamW(voice.parameters(), lr=0.005)
    for step in range(700):
        loss = F.cross_entropy(voice(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 and float(loss.detach()) < 0.0006:
            break
    if not all(voice.spell(key) == t for key, t in zip(rows, targets, strict=True)):
        raise RuntimeError("render")
    return dict(phrases=PHRASES, voice=voice.state_dict(), dictionary=(n, letters)), sum(
        p.numel() for p in voice.parameters()
    )


def audit(model):
    counts = Counter()
    miss = []
    for t, key in probes():
        for s, m in product((False, True), repeat=2):
            pred = model.read(t, s, m)
            expected = target(key, s, m)
            v = (pred.op, pred.time, pred.number) if pred else ("none",) * 3
            counts.update(
                total=1, right=int(v == expected), spurious=int(v != expected and expected[0] == "none")
            )
            if v != expected:
                miss.append((t, s, m, expected, v))
    return dict(counts, errors=miss)


def run(seed=1384753, steps=2800, draws=3200):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or report.exists():
        raise FileExistsError(ck)
    cfg = config(PARENT)
    a, b, c, blocked = data(seed, draws)
    print(len(a), len(b), len(c), flush=True)
    test = pack(c)
    x, o, ctx, y = pack(a + b)
    m = Episode.warm()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0012, weight_decay=0.008)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00006)
    start = monotonic()
    logs = []
    for step in range(1, steps + 1):
        m.train()
        i = torch.cat([torch.randint(len(a), (72,)), torch.randint(len(a), len(x), (32,))])
        w = int(x[i].ne(0).sum(1).max())
        out = m(x[i, :w], o[i, :w], ctx[i])
        loss = sum(F.cross_entropy(z, t) for z, t in zip(out, y[i].T, strict=True))
        for z, t in zip(out, y[i].T, strict=True):
            top, idx = z.topk(2, dim=1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            loss = loss + 0.08 * (4.7 + alt - z.gather(1, t[:, None])[:, 0]).relu().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if step == 1 or step % 700 == 0:
            row = dict(step=step, seconds=round(monotonic() - start, 2), **score(m, test))
            print(row, flush=True)
            logs.append(row)
    codes, params = phrases()
    with ck.open("xb") as f:
        torch.save(dict(episode=SCHEMA, reader=m.state_dict(), **codes), f)
    model = Episode.load()
    Voice.load()
    actual = audit(model)
    print(actual["right"], actual["total"], [r[0] for r in actual["errors"]][:20], flush=True)
    sources = {
        **cfg["sources"],
        **{
            k: digest(ROOT / k)
            for k in (
                Path(__file__).name,
                "word_episode.py",
                "word_episode_cases.py",
                "word_episode_course.py",
                "word_focus_carry.py",
            )
        },
    }
    result = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        reader=sum(p.numel() for p in model.parameters()),
        voice=params,
        sha256=digest(ck),
        parent=cfg["sha256"],
        sources=sources,
        history=logs,
        development=actual,
        blocked=blocked,
        examples=len(x),
        inputs=signature(a + b),
        counts=Counter(SCHEMA[0][i] for _, _, _, i, *_ in a + b),
        scope="Current utterance, four observed/unobserved contexts. These are reader checks, not conversation scores. Older pretraining may contain similar items.",
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
