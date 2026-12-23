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


def batch(n):
    role = torch.randint(len(ROLES), (n,))
    role[torch.rand(n) < 0.15] = 0
    cue = torch.randint(len(ACTS), (n,))
    cue[torch.rand(n) < 0.27] = 0
    obs = torch.rand(n, len(FEATURES))
    for i, p in ((0, 0.15), (1, 0.08), (2, 0.26), (6, 0.16), (7, 0.28), (8, 0.2), (9, 0.25)):
        obs[:, i] = (obs[:, i] < p).float()
    obs[:, 3:6] = obs[:, 3:6] ** 2.9
    obs[torch.rand(n) < 0.24, 3:6] = 0.0
    old = torch.rand(n, 2)
    old[torch.rand(n) < 0.35] = 0.0
    strict, missing, pending, sad, happy, curious, busy, again, prior_no, prior_yes, age = obs.T
    play, pressure = old.T * (1.0 - age * 0.88)
    cat, villain, knight = [(role == ROLES.index(k)).float() for k in ("cat", "villain", "knight")]
    pleasant = cue == ACTS.index("play")
    free = cue == ACTS.index("permission")
    urgent = (
        (cue == ACTS.index("urgent")) | (cue == ACTS.index("serious")) | (cue == ACTS.index("retry"))
    )
    play = (
        play * 0.72 + 0.56 * pleasant.float() + 0.19 * happy - 0.39 * sad - 0.65 * urgent.float()
    ).clamp(0, 1)
    pressure = (pressure * 0.77 + 0.72 * prior_no + 0.29 * again - 0.54 * prior_yes + 0.2 * sad).clamp(
        0, 1
    )
    drive = (
        0.34 * cat
        + 0.48 * villain
        - 0.26 * knight
        + play
        + 0.44 * free.float()
        + 0.22 * happy
        + 0.14 * busy
        - 0.29 * curious
        - 1.1 * pressure
        - 0.91 * sad
    )
    actions = torch.full_like(role, ACTIONS.index("answer"))

    def choose(mask, k):
        actions[mask] = ACTIONS.index(k)

    choose(drive > 0.73, "tease")
    choose((free | (cue == ACTS.index("offer"))) & (drive > 0.54), "decline")
    choose(urgent | (strict > 0) | (prior_no > 0), "answer")
    choose((cue == ACTS.index("offer")) & (actions == 0), "offer")
    choose((missing > 0), "clarify")
    for act, k in (
        ("describe", "describe"),
        ("interpret", "describe"),
        ("recall", "describe"),
        ("reason", "why"),
        ("no_result", "ack"),
        ("cancel", "cancel"),
        ("silent", "quiet"),
    ):
        choose(cue == ACTS.index(act), k)
    choose((missing > 0) & (actions == ACTIONS.index("describe")), "clarify")
    x = torch.cat([F.one_hot(role, len(ROLES)), F.one_hot(cue, len(ACTS)), obs], -1).float()
    return (x, old), (actions, torch.stack([play, pressure], 1))


def run(seed=654013, steps=4600):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m = Willingness()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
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
        if i % 460 == 0:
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
