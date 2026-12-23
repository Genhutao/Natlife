"""Paired teaching examples for independently understood but optional actions.

The preference distribution is a design prior, not observations of user feedback.
Priorities and simulated dialog outcomes are training-only supervision.
"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .willingness import ACTIONS, ACTS, FEATURES, NAME, ROLES, SCHEMA, Willingness
from .willingness_fit import batch as base

PARENT = NAME
VERSION = NAME + "_carry"


def batch(n):
    # Rehearse a second turn with exactly the same task. Contrast invitation,
    # a serious mood, a successful response and a refusal that needs repair.
    (x, old), (a, h) = base(n)
    b = n // 2
    i = torch.arange(b)
    role = torch.randint(len(ROLES), (b,))
    j = torch.randint(6, (b,))
    choices = ("plain", "permission", "plain", "play", "serious", "plain")
    cues = torch.tensor([ACTS.index(k) for k in choices])[j]
    x[:b] = 0
    x[i, role] = 1
    x[i, cues + len(ROLES)] = 1
    mood = torch.rand(b)
    sad = mood < 0.18
    joy = mood > 0.80
    refuse = torch.rand(b) < 0.17
    cue_old = torch.rand(b) < 0.39
    old[:b, 0] = cue_old * (0.5 + torch.rand(b) * 0.35)
    old[:b, 1] = torch.rand(b) * 0.065
    hurry = j == 4
    t = torch.rand(b) ** 2
    strict = torch.rand(b) < 0.12
    side = x[:b, len(ROLES) + len(ACTS) :]
    for key, v in (
        ("previous_no", refuse),
        ("strict", strict),
        ("elapsed", t),
        ("concern", sad * 0.91),
        ("delight", joy * 0.8),
        ("curiosity", torch.rand(b) * 0.21),
    ):
        side[:, FEATURES.index(key)] = v.float()
    rest = 1.0 - t * 0.9
    play = (old[:b, 0] * 0.8 * rest + (j == 3) * 0.77 + joy * 0.23 - sad * 0.64 - hurry * 0.92).clamp(
        0, 1
    )
    h[:b, 0] = play
    h[:b, 1] = (old[:b, 1] * 0.76 * rest + refuse * 0.86 + sad * 0.32).clamp(0, 1)
    familiar = (role == ROLES.index("cat")) | (role == ROLES.index("villain"))
    enabled = (~sad) & (~refuse) & (~hurry) & (~strict)
    optional = (j == 1) & (familiar | (play > 0.44))
    joke = ((play > 0.32) & familiar) | ((play > 0.66) & (role != ROLES.index("knight")))
    a[:b] = ACTIONS.index("answer")
    a[i[enabled & joke]] = ACTIONS.index("tease")
    a[i[enabled & optional]] = ACTIONS.index("decline")
    return (x, old), (a, h)


def run(seed=395135, steps=2530):
    dst = ROOT / "adapters" / (VERSION + ".pt")
    report = ROOT / "results" / ("train_" + VERSION + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = Willingness.load().train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.0017)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00022)
    stats = []
    test, (acts, carry) = batch(12500)
    for i in range(1, steps + 1):
        inp, (a, h) = batch(224)
        out, z = m(*inp)
        loss = F.cross_entropy(out, a) + 3.2 * F.mse_loss(z, h)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
        opt.step()
        schedule.step()
        if i % 253 == 0:
            with torch.no_grad():
                guess, state = m(*test)
                j = guess.argmax(-1)
                stats.append(
                    dict(
                        i=i,
                        same=int((j == acts).sum()),
                        tease=int((j == ACTIONS.index("tease")).sum()),
                        decline=int((j == ACTIONS.index("decline")).sum()),
                        state_mae=round(float((state - carry).abs().mean()), 6),
                    )
                )
                print(stats[-1], flush=True)
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=SCHEMA), f)
    report.write_text(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                presentations=steps * 224,
                valid=len(acts),
                stats=stats,
                params=sum(p.numel() for p in m.parameters()),
                source=digest(Path(__file__)),
                parent=digest(ROOT / "adapters" / (PARENT + ".pt")),
                model=digest(ROOT / "willingness.py"),
                sha256=digest(dst),
            ),
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    run()
