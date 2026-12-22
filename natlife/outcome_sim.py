"""Meta-fit a fast weight optimizer to streams of imperfect outcomes.

The hidden reward is not available to the optimizer. All learning and
evaluation streams come from locally generated worlds, not users.
"""

import argparse
import json
from pathlib import Path

import torch

from .concept_train import ROOT
from .continual import digest
from .outcome_update import SCHEMA, Optimizer


def streams(g, n, length, *, variant=False):
    def toss(shape):
        return torch.rand(shape, generator=g)

    def sign(p):
        return 2 * toss(p.shape).lt(p).float() - 1

    shape = (length, n)
    age = (toss(shape) ** 4 * (130 if variant else 65)).floor() + 1
    burden = (toss(shape) ** 6 * (2200 if variant else 860)).floor()
    age[0] = 0
    burden[0] = 0
    reliability = 0.28 + 0.65 * toss(shape)
    # Time and intervening trials create imperfect persistence.
    if variant:
        keep = 1 / (1 + age / 34 + burden / 800)
    else:
        keep = torch.exp(-age / 42 - burden / 1150)
    changes = sign(0.5 + 0.5 * keep)
    initial = sign(torch.full((n,), 0.5))
    state = changes.cumprod(0) * initial
    reported = state * sign(0.5 + 0.5 * reliability)
    return age, burden, reliability, reported, state


def forecast(net, batch, *, no_previous=False, no_age=False):
    age, interference, certainty, signal, _ = batch
    w = torch.zeros_like(age[0])
    projections = []
    for a, b, r, y in zip(age, interference, certainty, signal, strict=True):
        if no_age:
            a, b = torch.zeros_like(a), torch.zeros_like(b)
        w, p, _ = net(w, a, b, y, r)
        projections.append(p)
        if no_previous:
            w, _, _ = net(torch.zeros_like(w), a, b, y, r)
    return torch.stack(projections)[1:]


@torch.inference_mode()
def evaluate(net, seed, n=8192, *, variant=False):
    gen = torch.Generator().manual_seed(seed)
    batch = streams(gen, n, 17, variant=variant)
    _, _, quality, reward, state = batch
    t = torch.arange(1, len(state), dtype=quality.dtype).unsqueeze(1)

    def score(value):
        predicted = value * quality[1:]
        valid = predicted.abs() > 0.38
        return dict(
            brier=round(float((((predicted - reward[1:]) * 0.5) ** 2).mean()), 6),
            latent_brier=round(float((((value - state[1:]) * 0.5) ** 2).mean()), 6),
            covered=int(valid.sum()),
            future_correct=int(((predicted * reward[1:] > 0) & valid).sum()),
            direction=int((value * state[1:] > 0).sum()),
        )

    return dict(
        seed=seed,
        n=n,
        forecasts=n * 16,
        variant=variant,
        full=score(forecast(net, batch)),
        last_only=score(forecast(net, batch, no_previous=True)),
        no_aging=score(forecast(net, batch, no_age=True)),
        mean=score(reward.cumsum(0)[:-1] / t),
        naive=score(reward[:-1]),
        zero=score(torch.zeros_like(reward[:-1])),
    )


def train(name, steps, seed):
    if not name.startswith("n1_outcome_update") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    report = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or report.exists():
        raise FileExistsError(name)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed + 1)
    net = Optimizer()
    learning = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(learning, steps, eta_min=0.0002)
    stats = dict(
        seed=seed,
        steps=steps,
        batch=512,
        transitions=512 * 10 * steps,
        source=digest(Path(__file__)),
        model=digest(ROOT / "outcome_update.py"),
        parameters=sum(p.numel() for p in net.parameters()),
        curve=[],
        scope="Predictions of the next noisy report under synthetic drift. Signed outputs map to probabilities. No outcome from the predicted step enters its prediction. Same branch count and chronological histories per condition.",
    )
    for step in range(steps):
        data = streams(g, 512, 11)
        z = forecast(net, data)
        # Score a future report before it is observed. Conditional noise on the
        # future report affects the loss only, never the update of a past state.
        loss = (((z * data[2][1:] - data[3][1:]) * 0.5) ** 2).mean()
        learning.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        learning.step()
        sched.step()
        if not step or (step + 1) % 200 == 0 or step + 1 == steps:
            value = dict(step=step + 1, brier=round(float(loss.detach()), 6))
            stats["curve"].append(value)
            print(value, flush=True)
    torch.save(dict(model=net.eval().state_dict(), schema=SCHEMA), path)
    stats.update(
        sha256=digest(path),
        evaluation=evaluate(net, seed + 17433),
        shift=evaluate(net, seed + 21743, variant=True),
    )
    print(stats["evaluation"], flush=True)
    report.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_outcome_update_trace")
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--seed", type=int, default=821673)
    train(**vars(p.parse_args()))
