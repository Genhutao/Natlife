"""Teach a role to reconsider an idle turn using evidence, timing and affect."""

from dataclasses import astuple
from math import exp
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from .role_follow import (
    CAST,
    CHOICES,
    EVENTS,
    NAME,
    SCHEMA,
    VOICE,
    Observation,
    Speller,
    Volition,
    batch,
    intensity,
    vector,
)
from .role_follow_voice import phrases
from .word_sharing_fit import ROOT, digest, signature, write_report


def train_voice():
    rows = list(phrases())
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


def label(x):
    # Training labels only. A short reaction can point back one more step,
    # but a content-free entry must not invent what the pair was doing.
    link = x.cue == "attention" and x.earlier in (
        "contact",
        "affection",
        "compliment",
        "play",
        "sad",
        "joy",
        "company",
        "sound",
    )
    cue = x.earlier if link else x.cue
    if (
        not x.permission
        or not x.fresh
        or x.spoke
        or cue
        not in (
            "entry",
            "affection",
            "compliment",
            "play",
            "contact",
            "sound",
            "thanks",
            "company",
            "sad",
            "joy",
        )
    ):
        return "quiet", 0.0, False
    tension = x.hesitation > 0.63
    decision = dict(
        entry="presence",
        affection="warmth",
        compliment="delight",
        play="play",
        contact="curl",
        sound="voice",
        thanks="thanks",
        company="listen",
        sad="listen",
        joy="delight",
    )[cue]
    if tension and cue in ("contact", "affection", "play", "sound", "entry", "compliment"):
        decision = "listen"
    if cue == "contact" and x.energy > 0.65 and x.warmth < 0.37 and not tension:
        decision = "presence"
    base = dict(
        presence=-3.35,
        warmth=-2.25,
        curl=-2.55,
        play=-2.4,
        voice=-3.45,
        thanks=-3.25,
        listen=-3.2,
        delight=-2.8,
    )[decision]
    score = (
        base + 4.55 * x.silence - 2.3 * x.fade + 0.68 * x.urge - 1.85 * x.familiar - 0.76 * x.hesitation
    )
    score += 0.56 * (x.energy if decision in ("play", "voice", "delight") else x.warmth)
    return decision, 1 / (1 + exp(-score)), link


def draw(r):
    seconds = r.choice([r.random() * 10, r.random() * 36, r.random() * 170])
    return Observation(
        r.choice(CAST),
        r.choice(EVENTS),
        r.choice(EVENTS),
        r.random(),
        r.random(),
        r.choice([0.0, 0.0, r.random()]),
        intensity(seconds),
        seconds / 190,
        r.random(),
        r.choice([0.0, r.random()]),
        float(r.random() < 0.12),
        float(r.random() > 0.11),
        float(r.random() > 0.08),
    )


def pack(rows):
    d, p, a = zip(*map(label, rows), strict=True)
    return (
        batch(rows),
        torch.tensor([CHOICES.index(k) for k in d]),
        torch.tensor(p),
        torch.tensor(a, dtype=torch.long),
    )


@torch.inference_mode()
def measure(net, rows):
    x, act, p, link = pack(rows)
    choices, prob, source = net(x)
    vals = choices.argmax(1)
    offered = choices.softmax(1).amax(1).ge(0.88) & vals.ne(0)
    absent = act.eq(0)
    good = ~absent
    err = (prob.sigmoid()[:, 0] - p).abs()
    return dict(
        count=len(rows),
        motive=int(vals.eq(act).sum()),
        address=int(source.argmax(1).eq(link).sum()),
        missing=int(absent.sum()),
        false_invitation=int((offered & absent).sum()),
        positive=int(good.sum()),
        offered=int((offered & good).sum()),
        mae=float(err.mean()),
    )


def train(seed=12813, steps=2530):
    dest = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dest.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    r = Random(seed)
    rows = [draw(r) for _ in range(74000)]
    held = [draw(r) for _ in range(8400)]
    x, y, p, h = pack(rows)
    model = Volition()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0038, weight_decay=0.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    history = []
    for j in range(1, steps + 1):
        b = torch.randint(len(rows), (362,))
        z, score, k = model(x[b])
        loss = (
            F.cross_entropy(z, y[b])
            + F.cross_entropy(k, h[b])
            + 4 * F.binary_cross_entropy_with_logits(score[:, 0], p[b])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if j % 500 == 0 or j in (1, steps):
            history.append([j, round(float(loss.detach()), 5)])
            print(history[-1], flush=True)
    results = measure(model.eval(), held)
    print(results, flush=True)
    v, dic, voice = train_voice()
    with dest.open("xb") as f:
        torch.save(
            dict(schema=SCHEMA, voice=v.state_dict(), dictionary=dic, policy=model.state_dict()), f
        )
    sources = {
        k: digest(ROOT / k)
        for k in ("role_follow.py", "role_follow_voice.py", "role_goal_plan.py", Path(__file__).name)
    }
    write_report(
        report,
        dict(
            training=len(rows),
            inputs=signature(list(map(astuple, rows))),
            seed=seed,
            steps=steps,
            sha256=digest(dest),
            params=sum(t.numel() for t in model.parameters()),
            voice=voice,
            history=history,
            results=results,
            sources=sources,
            scope="Synthetic role-state and affect policy imitation, not human preferences or evidence of subjective experience. Address, willingness and lexical fit graded separately.",
        ),
    )
    print("done", voice, flush=True)


if __name__ == "__main__":
    train()
