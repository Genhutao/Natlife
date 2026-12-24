"""Offline, local disambiguation and short clarification speech."""

import json
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .imitation import NAME as PARENT
from .imitation_course import DEV as sounds
from .moment import LIMIT, inputs
from .moment_probes import DEV as moments
from .reference_probes import SOCIAL_DEV, TASK_DEV
from .role_goal_plan import vector
from .word_use import ACTIONS, COUNTS, NAME, PHRASES, SCHEMA, Voice, Words
from .word_use_course import examples, normalize, samples


def dataset(seed, draws):
    table = {}
    r = Random(seed)
    withheld = {normalize(t) for t, a, w in examples()}
    withheld.update(normalize(t) for t in SOCIAL_DEV + TASK_DEV)
    withheld.update(normalize(t) for d in (sounds, moments) for l in d.values() for t in l.split("|"))
    blocked = set(withheld)
    for i in range(draws):
        for t, a, w, c in samples(r):
            k = normalize(t)
            if not k or k in blocked or not 0 < len(t) <= LIMIT:
                continue
            if t in table and table[t] != (a, w, c):
                blocked.add(k)
                continue
            if w and t.count(w) != 1:
                raise ValueError("pointer ambiguity")
            table[t] = (a, w, c)
    keys = sorted({normalize(t) for t in table} - blocked)
    held = set(r.sample(keys, min(3500, len(keys) // 10)))
    train = []
    dev = []
    for t, (a, w, c) in table.items():
        k = normalize(t)
        if k in blocked:
            continue
        target = dev if k in held else train
        for context in [0, 1] if a == "call" else [r.randrange(2)]:
            action = "ask_sound" if a == "call" and not context else a
            l = t.index(w) if w else -100
            m = l + len(w) - 1 if w else -100
            target.append((t, context, ACTIONS.index(action), COUNTS.index(c), l, m))
    if set(normalize(t) for t, *_ in train) & (held | withheld):
        raise ValueError("training overlap")
    for split in (train, dev):
        r.shuffle(split)
        split.sort(key=lambda row: len(row[0]))
    return train, dev, len(blocked)


def pack(rows):
    x, y = inputs([row[0] for row in rows])
    t = torch.tensor([row[1:] for row in rows])
    return x, y, F.one_hot(t[:, 0], 2).float(), t[:, 1:]


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    x, o, c, y = data
    correct = Counter()
    for i in range(0, len(x), 256):
        j = slice(i, i + 256)
        n = int(x[j].ne(0).sum(1).max())
        z = torch.stack([v.argmax(-1) for v in net(x[j, :n], o[j, :n], c[j])], 1)
        match = (z == y[j]) | y[j].eq(-100)
        correct.update(
            action=int(match[:, 0].sum()),
            joint=int(match.all(1).sum()),
            total=len(z),
            spans=int(y[j, 2].ne(-100).sum()),
            exact_spans=int((match[:, 2:].all(1) & y[j, 2].ne(-100)).sum()),
        )
    return dict(correct)


def phrases():
    words = [
        ("想听我学什么声音呀？", "学哪种叫声好呢？", "想听我怎么叫呀？"),
        ("好呀，想来道算术题还是谜语？", "这次考你算术还是猜谜？", "想做什么题？我来出。"),
    ]
    rows = [(v, words[i // 3][i % 3]) for i, v in enumerate(product(*PHRASES))]
    width = max(len(t) for k, t in rows) + 1
    letters = ("", *sorted(set("".join(t for k, t in rows))))
    features = vector([k for k, t in rows], PHRASES)
    gold = torch.tensor([[letters.index(c) for c in t] + [0] * (width - len(t)) for k, t in rows])
    voice = Voice(PHRASES, width, letters)
    opt = torch.optim.AdamW(voice.parameters(), lr=0.005)
    for step in range(401):
        loss = F.cross_entropy(voice(features).transpose(1, 2), gold)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 and float(loss.detach()) < 0.0008:
            break
    if not all(voice.spell(k) == t for k, t in rows):
        raise ValueError("clarification not learned")
    return dict(voice=voice.state_dict(), dictionary=(width, letters), phrases=PHRASES), sum(
        p.numel() for p in voice.parameters()
    )


def development(net):
    counts = Counter()
    misses = []
    for t, a, w in examples():
        for active in (False, True):
            expected = "ask_sound" if a == "call" and not active else a
            key = net.read(t, active)
            x, v = (key.action, key.word) if key else ("pass", "")
            counts.update(rows=1, correct=int((x, v) == (expected, w)))
            if (x, v) != (expected, w):
                misses.append([t, active, expected, x, v])
    return dict(**counts, wrong=misses)


def run(steps=3200, seed=718930, draws=5000):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    target = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if target.exists() or report.exists():
        raise FileExistsError(target)
    train, validation, excluded = dataset(seed, draws)
    begin = monotonic()
    print("data", len(train), len(validation), excluded, flush=True)
    x, o, c, y = pack(train)
    val = pack(validation)
    r = Random(seed)
    model = Words.warm()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0011, weight_decay=0.008)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000085)
    hist = []
    for step in range(1, steps + 1):
        model.train()
        width = min(3800, len(train))
        lo = r.randint(0, len(train) - width)
        if r.random() < 0.08:
            lo = r.choice([0, len(train) - width])
        j = lo + torch.randint(width, (96,))
        n = int(x[j].ne(0).sum(1).max())
        logits = model(x[j, :n], o[j, :n], c[j])
        losses = [
            F.cross_entropy(z, t, reduction="sum") / t.ne(-100).sum().clamp_min(1)
            for z, t in zip(logits, y[j].T, strict=True)
        ]
        loss = 1.5 * losses[0] + 0.6 * losses[1] + 0.72 * (losses[2] + losses[3])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if step in (1, 100, steps) or step % 500 == 0:
            item = dict(
                step=step,
                seconds=round(monotonic() - begin, 2),
                loss=round(float(loss.detach()), 6),
                **evaluate(model, val),
            )
            hist.append(item)
            print(item, flush=True)
    voice, params = phrases()
    with target.open("xb") as f:
        torch.save(dict(model=model.state_dict(), schema=SCHEMA, **voice), f)
    counts = development(Words.load())
    print(counts["correct"], counts["rows"], counts["wrong"][:12], flush=True)
    sources = (
        "word_use.py",
        "word_use_course.py",
        Path(__file__).name,
        "imitation.py",
        "imitation_course.py",
        "moment.py",
        "joint_turn_data.py",
        "role_goal_plan.py",
        "relationship_activity_fit.py",
        "role_entry_intent.py",
        "response_attitude_fit.py",
        "moment_course.py",
        "moment_probes.py",
        "reference_probes.py",
    )
    data = dict(
        seed=seed,
        steps=steps,
        draws=draws,
        training=len(train),
        validation=len(validation),
        blocked=excluded,
        inputs=sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest(),
        counts=Counter(ACTIONS[i] for t, s, i, *_ in train),
        reader=sum(p.numel() for p in model.parameters()),
        voice=params,
        history=hist,
        development=counts,
        scope="Development tests of act and span, twice per prompt with and without a recent sound. No count or conversation grading here.",
        parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
        sha256=digest(target),
        sources={f: digest(ROOT / f) for f in sources},
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    run()
