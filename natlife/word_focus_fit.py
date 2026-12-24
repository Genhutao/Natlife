"""Replay the prior reader with positive, corrected and attributed speech.
Use semantic agreement across domains without access to raw turns at comparison.
"""

import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .moment import LIMIT
from .role_goal_plan import vector
from .word_focus import (
    COUNTS,
    INTENTS,
    NAME,
    PHRASES,
    SCHEMA,
    TOPICS,
    Focus,
    Speech,
)
from .word_focus_cases import prompts
from .word_focus_course import draw
from .word_focus_voice import sentences
from .word_scope_cases import all_examples
from .word_scope_fit import (
    BEFORE,
    ROOT,
    SOCIAL_DEV,
    TASK_DEV,
    config,
    digest,
    evaluate,
    moments,
    pack,
    signature,
    sounds,
)
from .word_scope_fit import NAME as PARENT
from .word_scope_fit import dataset as parent_data
from .word_use_course import examples, normalize


def data(seed, draws):
    cfg = config(PARENT)
    a, b, splits, _ = parent_data(cfg["seed"], cfg["draws"], config(BEFORE))
    prior = a + b
    if signature(prior) != cfg["inputs"]:
        raise ValueError("prior drift")
    new = {normalize(t) for t, *_ in prompts()}
    overlap = {normalize(row[0]) for row in prior} & new
    blocked = new | {normalize(t) for t, *_ in [*examples(), *all_examples()]}
    blocked.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    blocked.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    blocked.update(normalize(row[0]) for g in splits for row in g)
    r = Random(seed)
    table = {}
    for _ in range(draws):
        for t, k, v, cnt in draw(r):
            key = normalize(t)
            if not key or key in blocked or not 0 < len(t) <= LIMIT:
                continue
            if v and t.count(v) != 1:
                continue
            if key in table and table[key][1:] != (k, v, cnt):
                table.pop(key)
                blocked.add(key)
                continue
            table[key] = (t, k, v, cnt)

    # The prior "pass" covered negation, reported names and questions about
    # the source of a label. The new head separates the first and last.
    def keep(row):
        t, active, label, *_ = row
        k = normalize(t)
        if k in blocked or k in table:
            return False
        if label == 0 and any(
            fragment in t
            for fragment in (
                "没说",
                "叫我",
                "别叫我",
                "不要叫我",
                "叫做",
                "我不叫",
                "我并不叫",
                "名字不是",
                "我叫",
                "你喊我",
                "我的名字",
                "好奇",
                "想知道",
                "为什么叫",
                "怎么叫",
                "名儿",
                "不叫",
                "没有说",
                "我不是叫",
                "外号",
                "我刚才",
                "我没让",
                "我没有让",
                "我叫的",
                "我叫过",
                "我的称呼",
            )
        ):
            return False
        return True

    replay = [row for row in prior if keep(row)]
    familiar = {normalize(t) for t, *_ in prior}
    val = set(r.sample(sorted(set(table) - familiar), 2100))
    training = []
    validation = []
    for key, (t, k, v, count) in table.items():
        l = t.index(v) if v else -100
        e = l + len(v) - 1 if v else -100
        for ctx in [0, 1] if k == "call" else [r.randrange(2)]:
            y = "ask_sound" if k == "call" and not ctx else k
            row = (t, ctx, INTENTS.index(y), COUNTS.index(count if y == "call" else "none"), l, e)
            (validation if key in val else training).append(row)
    if {normalize(row[0]) for row in replay + training} & (blocked | val):
        raise ValueError("leak")
    return cfg, replay, training, validation, overlap


def wording():
    d = sentences()
    if set(d) != set(PHRASES[0]):
        raise ValueError("mismatch")
    pairs = list(product(*PHRASES))
    x = vector(pairs, PHRASES)
    targets = [d[k][PHRASES[1].index(v)] for k, v in pairs]
    width = max(map(len, targets)) + 1
    vocab = ("", *sorted(set("".join(targets))))
    y = torch.tensor([[vocab.index(c) for c in t] + [0] * (width - len(t)) for t in targets])
    m = Speech(PHRASES, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.004)
    for i in range(901):
        loss = F.cross_entropy(m(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i % 20 == 0 and float(loss.detach()) < 0.0007:
            break
    if [m.spell(k) for k in pairs] != targets:
        raise ValueError("wording")
    return dict(voice=m.state_dict(), dictionary=(width, vocab)), sum(p.numel() for p in m.parameters())


def link(m):
    train = [
        x for x in product(TOPICS, repeat=2) if all(TOPICS[t][0] not in ("self", "peer") for t in x)
    ]
    rest = [x for x in product(TOPICS, repeat=2) if x not in train]

    def labels(p):
        return torch.tensor([0 if a == b else 1 if TOPICS[a][0] == TOPICS[b][0] else 2 for a, b in p])

    y = labels(train)
    x = m.features(train)
    opt = torch.optim.Adam(m.parameters(), lr=0.036)
    for step in range(320):
        loss = F.cross_entropy(m(x), y, weight=1 / y.bincount().float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(
        train=len(train),
        held=len(rest),
        correct=int((m(m.features(rest)).argmax(-1) == labels(rest)).sum()),
    )


def check(m, items, overlap):
    wrong = []
    c = Counter()
    for t, a, v in items:
        if normalize(t) in overlap:
            continue
        for ctx in (False, True):
            expected = "ask_sound" if a == "call" and not ctx else a
            row = m.read(t, ctx)
            got = (row.action, row.word) if row else ("pass", "")
            c.update(rows=1, right=int(got == (expected, v)))
            if got != (expected, v):
                wrong.append([t, ctx, expected, v, *got])
    return dict(c, errors=wrong)


def run(seed=704316, steps=3100, draws=5100):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    old, base, more, val, overlap = data(seed, draws)
    print("datasets", len(base), len(more), len(val), len(overlap), flush=True)
    model = Focus.warm(PARENT)
    x, o, c, y = pack(base + more)
    test = pack(val)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00078, weight_decay=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000036)
    logs = []
    start = monotonic()
    for step in range(1, steps + 1):
        model.train()
        i = torch.cat(
            [
                torch.randint(len(base), (44,)),
                torch.randint(len(base), len(x), (56,)),
                torch.randint(min(8000, len(base)), (8,)),
            ]
        )
        n = int(x[i].ne(0).sum(1).max())
        out = model(x[i, :n], o[i, :n], c[i])
        loss = sum(
            F.cross_entropy(z, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for z, t in zip(out, y[i].T, strict=True)
        )
        for scores, t in zip(out, y[i].T, strict=True):
            top, idx = scores.topk(2, -1)
            alt = torch.where(idx[:, 0] == t, top[:, 1], top[:, 0])
            mask = t.ne(-100)
            margin = (4.8 + alt - scores.gather(1, t.clamp_min(0)[:, None])[:, 0]).relu()
            loss = loss + 0.08 * (margin * mask).sum() / mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1, steps) or step % 700 == 0:
            row = dict(step=step, seconds=round(monotonic() - start, 2), **evaluate(model, test))
            print(row, flush=True)
            logs.append(row)
    pairs = link(model.link)
    voice, params = wording()
    with target.open("xb") as f:
        torch.save(dict(model=model.state_dict(), schema=SCHEMA, **voice), f)
    m = Focus.load()
    Speech.load()
    dev = check(m, prompts(), overlap)
    earlier = check(m, examples(), set())
    general = check(m, all_examples(), set())
    for d in (dev, earlier, general):
        print(d["right"], d["rows"], d["errors"][:6], flush=True)
    print(pairs, flush=True)
    sources = {
        **old["sources"],
        **{
            k: digest(ROOT / k)
            for k in (
                "word_focus.py",
                "word_focus_cases.py",
                "word_focus_voice.py",
                "word_focus_course.py",
                Path(__file__).name,
            )
        },
    }
    record = dict(
        scope="Development reader probes. Earlier pass controls can have an intentionally new meaning. Relation evaluation uses gold concept factors only.",
        seed=seed,
        steps=steps,
        draws=draws,
        replayed=len(base),
        added=len(more),
        counts=Counter(INTENTS[i] for _, _, i, *_ in more),
        inputs=signature(base + more),
        parent=old["sha256"],
        sources=sources,
        excluded_parent_hashes=[sha256(k.encode()).hexdigest() for k in sorted(overlap)],
        validation=logs,
        pairs=pairs,
        development=dev,
        earlier=earlier,
        prior_dev=general,
        reader=sum(p.numel() for p in m.parameters()),
        voice=params,
        sha256=digest(target),
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
