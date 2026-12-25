"""Train on directed sharing, learned mention boundaries and scene transitions."""

from collections import Counter
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .native_trace_fit import write_report
from .word_adjustment import PARENT as ANCESTOR
from .word_adjustment_cases import cases
from .word_contrast_cases import items
from .word_gesture_fit import (
    ROOT,
    config,
    digest,
    exchange_held,
    held,
    normalize,
    signature,
)
from .word_sharing import (
    FORMAT,
    HEADS,
    LIMIT,
    NAME,
    STATE,
    VOICE,
    Share,
    Speller,
    inputs,
    interpret,
    vector,
)
from .word_sharing_cases import checks
from .word_sharing_course import EMPTY, KNOWN, generate, speaker, target
from .word_sharing_lines import voice_rows

MODEL = ROOT / "adapters" / (NAME + ".pt")
REPORT = ROOT / "results" / ("train_" + NAME + ".json")


def controls():
    for i, (s, *_) in enumerate([*cases(), *held(), *exchange_held(), *items()]):
        yield s, KNOWN[i % len(KNOWN)], "other", "", False


def lessons(seed, draws):
    r = Random(seed)
    skip = {normalize(t) for t, *_ in [*checks(), *controls()]}
    table = {}
    conflicts = set()
    for i in range(draws):
        for row in generate(r, i):
            t, c, op, noun, sad = row
            k = normalize(t)
            key = (k, c)
            if k in skip or not k or len(t) > LIMIT or key in conflicts:
                continue
            if key in table and table[key][2:] != row[2:]:
                del table[key]
                conflicts.add(key)
            else:
                table[key] = row
    reserve = set(r.sample(sorted({k for k, c in table}), 2600))
    train, valid = [], []
    for (k, _), v in table.items():
        (valid if k in reserve else train).append(v)
    # The deployed narrator is a source of supervised examples, checked
    # separately for read-back fidelity, never counted as unseen language.
    fixed = list(speaker())
    known = {normalize(t) for t, *_ in fixed}
    valid = [x for x in valid if normalize(x[0]) not in known]
    return train + fixed * 40, valid, len(conflicts)


def gold(row):
    t, c, op, item, sad = row
    st = t.index(item) if item else -100
    return [k.index(v) for k, v in zip(HEADS, target(op, c, item, sad), strict=True)] + [
        st,
        st + len(item) - 1 if item else -100,
    ]


def pack(rows):
    return (
        *inputs([r[0] for r in rows]),
        vector([r[1] for r in rows], STATE),
        torch.tensor([gold(row) for row in rows]),
    )


def train_voice():
    rows = list(voice_rows())
    x, y = zip(*rows, strict=True)
    vocab = ("", *sorted(set("".join(y))))
    width = max(map(len, y)) + 1
    features = vector(x, VOICE)
    targets = torch.tensor([[vocab.index(k) for k in s] + [0] * (width - len(s)) for s in y])
    m = Speller(VOICE, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.005, weight_decay=0.002)
    for j in range(1, 1251):
        z = m(features)
        loss = F.cross_entropy(z.transpose(1, 2), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j % 25 == 0 and z.argmax(-1).eq(targets).all() and float(loss.detach()) < 0.001:
            break
    assert all(m.spell(f) == s for f, s in rows)
    return (
        m,
        (width, vocab),
        dict(
            count=len(rows),
            steps=j,
            inputs=signature(rows),
            parameters=sum(p.numel() for p in m.parameters()),
        ),
    )


@torch.inference_mode()
def evaluate(net, rows, n=28):
    x, o, ctx, t = pack(rows)
    net.eval()
    errors = []
    classes = {}
    raw = 0
    for j in range(0, len(x), 158):
        b = slice(j, j + 158)
        z = net(x[b], o[b], ctx[b])
        raw += int(z[0].argmax(1).eq(t[b, 0]).sum())
        for i, (s, c, k, item, sad) in enumerate(rows[b]):
            y = interpret(z, i)
            want = target(k, c, item, sad)
            got = (
                (y.act, y.party, y.source, y.affect, y.effect, y.phase) if y else target("other", EMPTY)
            )
            noun = s[y.start : y.end] if y else ""
            ok = got == want and item == noun
            classes.setdefault(k, Counter()).update(count=1, passed=int(ok))
            if not ok:
                errors.append(
                    [
                        s,
                        c[1:],
                        k,
                        item,
                        got[0],
                        got[4],
                        noun,
                        HEADS[0][int(z[0][i].argmax())],
                        round(float(z[0][i].softmax(0).max()), 3),
                    ]
                )
    return dict(
        count=len(rows), passed=len(rows) - len(errors), raw=raw, groups=classes, errors=errors[:n]
    )


def run(seed=90367, draws=1750, steps=2850):
    if MODEL.exists() or REPORT.exists():
        raise FileExistsError(NAME)
    start = monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    old = config(ANCESTOR)
    train, val, n = lessons(seed, draws)
    total = len(train)
    print(total, len(val), n, Counter(t[2] for t in train), flush=True)
    x, o, c, y = pack(train)
    net = Share.warm()
    groups = [(k, p) for k, p in net.named_parameters()]
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p
                    for k, p in groups
                    if k.split(".")[0] not in ("answers", "emb", "outcome", "locate")
                ],
                lr=0.00094,
            ),
            dict(params=net.emb.parameters(), lr=0.0028),
            dict(
                params=list(net.answers.parameters())
                + list(net.locate.parameters())
                + list(net.outcome.parameters()),
                lr=0.0021,
            ),
        ],
        weight_decay=0.006,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000055)
    index = [(y[:, 0] == j).nonzero().flatten() for j in range(len(HEADS[0]))]
    trace = []
    for step in range(1, steps + 1):
        b = torch.cat(
            [
                u[torch.randint(len(u), (sz,))]
                for u, sz in zip(index, (56, 14, 24, 16, 7, 7, 15, 7, 7, 8), strict=True)
            ]
        )
        w = int(x[b].ne(0).sum(1).max())
        net.train()
        z = net(x[b, :w], o[b, :w], c[b])
        loss = 0
        for logits, t, weight in zip(
            z, y[b].T, (1, 0.36, 0.63, 0.46, 0.65, 0.41, 0.33, 0.33), strict=True
        ):
            valid = t.ne(-100)
            if valid.any():
                loss = loss + weight * F.cross_entropy(logits[valid], t[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 1 or step % 500 == 0 or step == steps:
            trace.append((step, round(float(loss.detach()), 5), round(monotonic() - start, 2)))
            print(trace[-1], flush=True)
    m, d, metrics = train_voice()
    with MODEL.open("xb") as f:
        torch.save(dict(format=FORMAT, reader=net.state_dict(), voice=m.state_dict(), dictionary=d), f)
    seen = {normalize(s) for s, *_ in train}
    fresh = [x for x in checks() if normalize(x[0]) not in seen]
    for group in (fresh, list(controls()), val):
        assert not seen.intersection(normalize(x[0]) for x in group)
    results = {
        k: evaluate(net, rows, 200 if k == "replay" else 18)
        for k, rows in (
            ("generated", val),
            ("replay", fresh),
            ("controls", list(controls())),
            ("narrator", list(speaker())),
        )
    }
    print([(k, z["passed"], z["count"]) for k, z in results.items()], flush=True)
    extra = [
        "word_sharing.py",
        "word_sharing_course.py",
        "word_sharing_lines.py",
        "word_sharing_cases.py",
        "word_adjustment.py",
        "word_adjustment_cases.py",
        "word_adjustment_course.py",
        "word_gesture_fit.py",
        "word_gesture_course.py",
        "word_exchange_course.py",
        "word_contrast_cases.py",
        "preference_voice.py",
        Path(__file__).name,
    ]
    write_report(
        REPORT,
        dict(
            seed=seed,
            steps=steps,
            draws=draws,
            parent=old["sha256"],
            sha256=digest(MODEL),
            sources={**old["sources"], **{f: digest(ROOT / f) for f in extra}},
            training=total,
            text_count=len(seen),
            unique=len(set(train)),
            ambiguous=n,
            inputs=signature(train),
            params=sum(p.numel() for p in net.parameters()),
            voice=metrics,
            history=trace,
            results=results,
            scope="A directed scene, not real feeding or receipt. Synthetic paraphrases share families. Recent failure patterns are regression. Narrator measures fit, not transfer. Each context variant counts once.",
        ),
    )


if __name__ == "__main__":
    run()
