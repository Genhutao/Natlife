"""Fit editor, lexical generation and instruction reading separately for ablation."""

import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .program_model import BOS, EOS, lex, vocabulary
from .program_sketch import (
    CODE,
    CONTEXT,
    FORMAT,
    LIMIT,
    NAME,
    PARENT,
    PLAN,
    REQUEST,
    Edit,
    Intent,
    Writer,
    read,
    shared,
    tokens,
    vector,
)
from .program_sketch_course import contexts, desired, fixed, lessons, lines
from .word_inquiry_course import probe
from .word_sharing import Sharing
from .word_sharing_fit import (
    ROOT,
    checks,
    config,
    controls,
    digest,
    signature,
    write_report,
)

HOLD = (("cpp", "literal", "loop"), ("c", "diff", "single"), ("python", "smaller", "single"))


def norm(s):
    return "".join(v for v in unicodedata.normalize("NFKC", s).lower() if v not in " ,，。！!?？　\t\n")


def data(seed, n):
    r = Random(seed)
    reserve = list(fixed())
    older = list(dict.fromkeys(s for s, *_ in [*controls(), *checks(), *probe()] if len(s) <= LIMIT))
    forbidden = {norm(s) for s, *_ in reserve} | set(map(norm, older))
    seen = {}
    amb = set()
    for i in range(n):
        for t, a, v in lessons(r, i):
            key = norm(t)
            if key in forbidden or key in amb or len(t) > LIMIT:
                continue
            if key in seen and seen[key][1:] != (a, v):
                if seen[key][1] == a and v:
                    continue
                amb.add(key)
                seen.pop(key)
            else:
                seen[key] = (t, a, v)
    hold = set(r.sample(sorted(seen), 3600))
    train = [row for k, row in seen.items() if k not in hold]
    return (
        train,
        dict(
            generated=[row for k, row in seen.items() if k in hold],
            transfer=reserve,
            controls=[(s, ("other", "none", "none", "none"), "") for s in older],
        ),
        len(amb),
    )


def train_writer():
    banned = set(HOLD)
    rows = [(k, s) for k, s in lines() if k not in banned]
    cfg, programs = zip(*rows, strict=True)
    vocab = vocabulary(programs)
    assert all(s not in programs for k, s in lines() if k in banned)
    raw = [[BOS] + [vocab.index(t) for t in lex(s)] + [EOS] for s in programs]
    limit = max(map(len, raw))
    xy = torch.tensor([s + [0] * (limit - len(s)) for s in raw])
    x, y = xy[:, :-1], xy[:, 1:]
    enc = vector(cfg, CODE)
    net = Writer(vocab)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.002)
    for i in range(1, 751):
        z, _ = net(enc, x)
        loss = F.cross_entropy(z.transpose(1, 2), y, ignore_index=0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if (
            i % 25 == 0
            and z.argmax(2).masked_fill(y.eq(0), 0).eq(y).all()
            and float(loss.detach()) < 0.0018
        ):
            break
    net.eval()
    assert net.generate(cfg) == list(programs)
    review = [(k, s) for k, s in lines() if k in banned]
    alt = net.generate([k for k, _ in review])
    exact = [s == v for (_, s), v in zip(review, alt, strict=True)]
    info = dict(
        used=len(rows),
        ignored=HOLD,
        steps=i,
        training_hash=signature(rows),
        exact_train=len(rows),
        transfer=exact,
        params=sum(p.numel() for p in net.parameters()),
    )
    print("writer", info, flush=True)
    return net, info


def train_edit(train):
    req = sorted({e for t, e, v in train})
    states = list(contexts())
    rows = [(e, c) for e in req for c in states]
    x = vector([a + b for a, b in rows], REQUEST + CONTEXT)
    y = torch.tensor([[l.index(t) for l, t in zip(PLAN, desired(e, c), strict=True)] for e, c in rows])
    net = Edit()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0045, weight_decay=0.0007)
    for j in range(1, 2501):
        ids = torch.randint(len(rows), (504,))
        score = net(x[ids])
        loss = sum(F.cross_entropy(z, r) for z, r in zip(score, y[ids].T, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 100 == 0:
            with torch.no_grad():
                pred = net(x)
                clear = torch.stack(
                    [
                        (m.argmax(1) == h) & (m.softmax(1).amax(1) > 0.935)
                        for m, h in zip(pred, y.T, strict=True)
                    ]
                ).all(0)
                if clear.all():
                    break
    meta = dict(
        count=len(rows),
        inputs=signature(rows),
        steps=j,
        clear=int(clear.sum()),
        params=sum(p.numel() for p in net.parameters()),
    )
    print("editor", meta, flush=True)
    return net.eval(), meta


def labels(rows):
    result = []
    for t, y, v in rows:
        groups = [l.index(k) for l, k in zip(REQUEST, y, strict=True)]
        if v:
            i = t.index(v)
            if t.count(v) > 1:
                i = next(
                    (p for p in range(1, len(t)) if t.startswith(v, p) and t[p - 1] in "“‘「『\"'"), i
                )
            result.append(groups + [i, i + len(v) - 1])
        else:
            result.append(groups + [-100, -100])
    return torch.tensor(result)


@torch.inference_mode()
def validate(base, net, rows):
    groups = defaultdict(Counter)
    wrong = []
    net.eval()
    for start in range(0, len(rows), 134):
        chunk = rows[start : start + 134]
        x, o, s = tokens([t for t, *_ in chunk])
        z = net(*shared(base, x, o), s)
        for i, (t, y, v) in enumerate(chunk):
            got = read(z, t, i)
            ok = (got is None and y[0] == "other") or bool(got and got.fields == y and got.text == v)
            groups[y[0]].update(count=1, passed=int(ok))
            if not ok:
                wrong.append([t, y, v, got.fields if got else None, got.text if got else ""])
    return dict(count=len(rows), passed=len(rows) - len(wrong), errors=wrong[:65], groups=groups)


def fit(seed=871436, steps=3310, draws=3410):
    path = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if path.exists() or dst.exists():
        raise FileExistsError(NAME)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    parent = config(PARENT)
    base = Sharing.load(PARENT).reader.eval().requires_grad_(False)
    writer, wstats = train_writer()
    train, tests, bad = data(seed, draws)
    print(len(train), Counter(y[0] for t, y, v in train), bad, flush=True)
    edit, estats = train_edit(train)
    net = Intent()
    ids, order, alpha = tokens([t for t, *_ in train])
    Y = labels(train)
    pools = defaultdict(list)
    for j, (_, y, v) in enumerate(train):
        kind, lang, task, count = y
        group = kind
        if kind == "start":
            group = "start_" + (
                "literal" if task == "literal" else "hello" if task == "hello" else "math"
            )
        if kind == "revise":
            group = "edit_" + (
                "lang" if lang != "none" else "count" if count != "none" else "text" if v else "math"
            )
        pools[group].append(j)
    sizes = dict(
        other=46,
        start_math=16,
        start_hello=13,
        start_literal=16,
        ask=8,
        unclear=8,
        edit_text=8,
        edit_count=8,
        edit_math=8,
        edit_lang=8,
        language=6,
        execution=6,
    )
    ix = [(torch.tensor(group), sizes[g]) for g, group in pools.items()]
    opt = torch.optim.AdamW(net.parameters(), lr=0.00185, weight_decay=0.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000048)
    history = []
    for j in range(1, steps + 1):
        b = torch.cat([indices[torch.randint(len(indices), (sz,))] for indices, sz in ix])
        w = int(ids[b].ne(0).sum(1).max())
        z = net(*shared(base, ids[b, :w], order[b, :w]), alpha[b, :w])
        targets = Y[b]
        loss = sum(
            a * F.cross_entropy(q, y)
            for q, y, a in zip(z, targets.T, (1.0, 0.8, 0.83, 0.6, 0.44, 0.44), strict=True)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if j in (1, steps) or j % 400 == 0:
            history.append((j, round(float(loss.detach()), 6)))
            print(history[-1], flush=True)
    results = {k: validate(base, net, v) for k, v in tests.items()}
    print([(k, v["passed"], v["count"]) for k, v in results.items()], flush=True)
    with path.open("xb") as f:
        torch.save(
            dict(
                format=FORMAT,
                projection=PARENT,
                parent=parent["sha256"],
                reader=net.state_dict(),
                writer=writer.state_dict(),
                vocab=writer.vocab,
                edit=edit.state_dict(),
            ),
            f,
        )
    extra = (
        "program_sketch.py",
        "program_model.py",
        "program_sketch_course.py",
        Path(__file__).name,
        "word_inquiry_course.py",
        "word_inquiry.py",
        "word_sharing_fit.py",
    )
    write_report(
        dst,
        dict(
            seed=seed,
            draws=draws,
            steps=steps,
            training=len(train),
            ambiguous=bad,
            inputs=signature(train),
            params=sum(p.numel() for p in net.parameters()),
            sha256=digest(path),
            parent=parent["sha256"],
            sources={**parent["sources"], **{k: digest(ROOT / k) for k in extra}},
            history=history,
            writer=wstats,
            editor=estats,
            results=results,
            scope="Synthetic introductory programs; evaluation of recognition, not independent code pass@1. Transfer includes prior failures. Compare writer against exact teaching text separately from execution, using per-turn fields.",
        ),
    )


if __name__ == "__main__":
    fit()
