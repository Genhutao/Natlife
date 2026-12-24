"""Distil simulated preferences into a recurrent affect and action policy."""

import json
from itertools import product

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_plan import Speller
from .word_acting import (
    FORMAT,
    MOTION,
    NAME,
    POSE,
    VOCAB,
    Actor,
    Policy,
    vector,
)
from .word_acting_lines import utterances


def examples(n):
    # Independent cues and recent action memory. Rank preferences in the
    # supervision only. No script or schedule is available to the policy.
    cue = torch.randint(4, (n,))
    stim = F.one_hot(cue, 4).float()
    before = (torch.rand(n, 3) * 2 - 1) * torch.rand(n, 1)
    leading = torch.rand(n) < 0.15
    before[leading] = 0.0
    pose = torch.randint(len(POSE), (n,))
    pose[leading] = 0
    fatigue = (torch.rand(n, len(MOTION)) < 0.17).float() * torch.rand(n, len(MOTION))
    fatigue = torch.maximum(
        fatigue, F.one_hot(pose, len(POSE))[:, 1:].float() * torch.rand(n, 1).mul(0.5).add(0.5)
    )
    fatigue[leading] = 0.0
    x = torch.cat([stim, before, F.one_hot(pose, len(POSE)).float(), fatigue], 1)
    state = torch.tanh(
        before * torch.tensor([0.76, 0.68, 0.65])
        + torch.tensor([[0.04, 0.08, 0], [0.96, -0.72, 0], [0.03, 1.0, 0], [-0.13, -0.05, 1.25]])[cue]
    )
    priority = torch.tensor(
        [
            [1.25, 0.88, 0.80, 0.68, 0.2, 0.11, 0.09, 0.14, 0.12, 0.19, 0.06, 0.11],
            [-0.4, 0.1, 0.2, -0.2, 1.12, 1.0, 0.93, 0.87, -1.0, -1.0, -1.0, -0.3],
            [-0.5, 0.34, 0.21, 0.55, -0.5, -1.0, -0.6, -0.65, 1.16, 1.1, 0.85, 0.57],
            [0.1, 0.34, 0.2, 0.46, 0.17, 0.11, 0.07, 0.24, 0.12, 0.26, 0.15, 0.21],
        ]
    )[cue]
    feeling = state @ torch.tensor(
        [
            [0, 0.2, 0.1, -0.1, 1.0, 0.92, 1.04, 1.12, 0, 0, -0.1, 0],
            [0, 0.1, 0, 0.3, -0.8, -1.0, -0.86, -0.72, 1.65, 1.7, 1.6, 1.55],
            [-1.0, 0.6, -0.5, 0.74, -0.25, 0.25, 0.17, 0.34, 0, 0.23, 0.33, 0.61],
        ]
    )
    q = priority + feeling - (3.8 + state[:, 2:] * 0.9) * fatigue
    # A pause after a rush, and an invitation after making contact.
    q[pose == POSE.index("dash"), MOTION.index("hide")] += 0.52
    q[pose == POSE.index("tap"), MOTION.index("invite")] += 0.47
    q[pose == POSE.index("curl"), MOTION.index("purr")] += 0.39
    return x, state, q


def voice():
    script = utterances()
    keys = list(product(*VOCAB))
    words = [script[k][VOCAB[1].index(v)] for k, v in keys]
    assert len(words) == len(set(words)) and set(script) == set(VOCAB[0])
    x = vector(keys, VOCAB)
    vocab = ("", *sorted(set("".join(words))))
    width = max(map(len, words)) + 1
    y = torch.tensor([[vocab.index(c) for c in t] + [0] * (width - len(t)) for t in words])
    v = Speller(VOCAB, width, vocab)
    opt = torch.optim.AdamW(v.parameters(), lr=0.0045)
    for step in range(560):
        loss = F.cross_entropy(v(x).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 and float(loss.detach()) < 0.0009:
            break
    if any(v.spell(k) != w for k, w in zip(keys, words, strict=True)):
        raise ValueError("unreliable wording")
    return v, (width, vocab), len(words)


def run(seed=121753, steps=2000):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    ck = ROOT / "adapters" / (NAME + ".pt")
    dst = ROOT / "results" / ("train_" + NAME + ".json")
    if ck.exists() or dst.exists():
        raise FileExistsError(ck)
    net = Policy()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0036)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00014)
    for _ in range(steps):
        x, s, q = examples(176)
        a, b = net(x)
        loss = (
            4 * F.mse_loss(a, s) + F.mse_loss(b, q) + 0.09 * F.cross_entropy(b * 5, (q * 5).softmax(-1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.inference_mode():
        x, s, q = examples(6000)
        a, b = net(x)
        best = b.argmax(-1)
        score = dict(
            simulated=len(s),
            matched=int(best.eq(q.argmax(-1)).sum()),
            mean_regret=float((q.amax(1) - q.gather(1, best[:, None]).flatten()).mean()),
            state_mae=float((a - s).abs().mean()),
        )
    v, d, n = voice()
    print(score, n, flush=True)
    with ck.open("xb") as f:
        torch.save(dict(policy=net.state_dict(), voice=v.state_dict(), format=FORMAT, dictionary=d), f)
    Actor.load()
    info = dict(
        seed=seed,
        steps=steps,
        examples=steps * 176,
        parameters=sum(p.numel() for p in net.parameters()),
        voice=sum(p.numel() for p in v.parameters()),
        lines=n,
        sha256=digest(ck),
        sources={
            k: digest(ROOT / k)
            for k in (
                "word_acting.py",
                "word_acting_lines.py",
                "word_acting_fit.py",
                "role_goal_plan.py",
            )
        },
        policy=score,
        scope="Synthetic action preferences for one role. No claim of sentience, measured human preference or unrestricted generation.",
    )
    with dst.open("x", encoding="utf8") as f:
        json.dump(info, f, ensure_ascii=False, allow_nan=False, indent=2)


if __name__ == "__main__":
    run()
