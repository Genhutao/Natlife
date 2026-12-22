"""Learn relative utility and cost from counterfactual workloads with variable demand."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .mental_pace import CHOICES, FIELDS, Tempo


def tasks(g, n):
    def u():
        return torch.rand(n, generator=g)

    available = (u() < 0.69).float()
    load = available * torch.randint(1, 6, (n,), generator=g).float() / 5
    conflict = (u() < 0.18).float() * available
    depth = (u() < 0.22).float() * (0.75 + 0.25 * u()) * available
    open_ = torch.maximum((u() < 0.28).float() * available, (depth > 0).float())
    activity = (u() < 0.14).float()
    plan = (u() < 0.18).float()
    feeling = (u() < 0.24).float() * u() * available
    recent = (u() < 0.82).float() * u()
    idle = u()
    tired = u() ** 1.6
    novelty = u()
    busy = (u() < 0.18).float()
    x = torch.stack(
        (
            available,
            load,
            open_,
            conflict,
            depth,
            activity,
            plan,
            feeling,
            recent,
            idle,
            tired,
            novelty,
            busy,
        ),
        -1,
    )

    # Expected benefit under additional computation. Easy tasks saturate
    # quickly. Harder observations often require several propagation steps.
    diff = (
        0.12
        + 0.32 * load
        + 0.37 * open_
        + 0.44 * conflict
        + 0.36 * depth
        + 0.39 * activity
        + 0.24 * plan
        + 0.31 * feeling
    ).clamp_max(1.0)
    value = (
        0.25
        + 0.22 * recent
        + 0.32 * load
        + 0.7 * open_
        + 0.72 * conflict
        + 0.42 * depth
        + 0.68 * activity
        + 0.35 * plan
        + 0.54 * feeling
    )
    effort = torch.tensor([0.24, 0.60, 1.0])[None]
    reach = (1.0 - torch.exp(-effort * (3.2 - 2.4 * diff[:, None]))) * (1 - 0.60 * diff[:, None])
    reach = reach + 0.60 * diff[:, None] * effort.pow(1.0 + 0.80 * diff[:, None])
    cost = (0.27 + 0.19 * tired + 0.10 * busy)[:, None] * effort + 0.21 * effort.square()
    work = available[:, None] * value[:, None] * reach - cost
    rest = 0.022 + 0.035 * tired
    creative = (
        0.62 * idle * novelty
        - 0.205
        - 0.63 * available
        - 0.55 * busy
        - 0.33 * recent
        - 0.37 * activity
        - 0.32 * plan
        - 0.12 * tired
    )
    rewards = torch.cat((rest[:, None], creative[:, None], work), -1)
    speed = (
        0.24
        + 0.48 * available * diff
        + 0.25 * activity
        + 0.14 * plan
        + 0.14 * recent
        + 0.22 * available
        - 0.17 * tired
        + 0.16 * idle * novelty
    ).clamp(0.05, 1.0)
    return x, rewards, speed


@torch.no_grad()
def validate(net, seed):
    x, truth, rate = tasks(torch.Generator().manual_seed(seed), 32000)
    out = {}
    for name, columns in (
        ("full", ()),
        ("without_work", (1, 2, 3, 4, 5, 6)),
        ("no_affect", (7,)),
        ("without_rest_history", (8, 9, 10, 11)),
    ):
        y = x.clone()
        if columns:
            y[:, columns] = 0
        q, tempo = net(y)
        selected = q.argmax(1)
        missed = truth.max(1).values - truth.gather(1, selected[:, None]).flatten()
        out[name] = dict(
            correct=int((selected == truth.argmax(1)).sum()),
            n=len(x),
            cost=round(float(missed.mean()), 6),
            clock_mae=round(float((rate - tempo).abs().mean()), 6),
            actions={k: int((selected == i).sum()) for i, k in enumerate(CHOICES)},
        )
    return out


def train(name, steps, seed):
    if not name.startswith("n1_tempo") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Tempo()
    g = torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00025)
    for _ in range(steps):
        x, r, c = tasks(g, 288)
        q, tempo = net(x)
        loss = (
            F.mse_loss(q, r) * 4
            + F.mse_loss(tempo, c)
            + 0.025 * F.kl_div(F.log_softmax(q * 16, -1), F.softmax(r * 16, -1), reduction="batchmean")
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    stats = validate(net.eval(), seed + 3719)
    torch.save(dict(schema=(FIELDS, CHOICES), model=net.state_dict()), dest)
    result = dict(
        seed=seed,
        steps=steps,
        batch=288,
        parameters=sum(p.numel() for p in net.parameters()),
        source=digest(Path(__file__)),
        sha256=digest(dest),
        diagnostic=stats,
        scope="Simulated counterfactual utility. Agreement with synthetic teaching targets, not an empirical measure of human preferences.",
    )
    (ROOT / "results" / f"train_{name}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_tempo")
    p.add_argument("--steps", type=int, default=3800)
    p.add_argument("--seed", type=int, default=73521)
    train(**vars(p.parse_args()))
