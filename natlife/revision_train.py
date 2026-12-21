"""Distil updates from independent current, prior-day, disputed, and concurrent observations."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .concurrent_mood import INDEX, READOUT, REQUESTS
from .continual import digest
from .deliberation_train import AFFECT, OUTPUTS, Teacher, series
from .dialogue_state import SIGNALS, N
from .neural_dialogue import restore
from .revised_mood import Revisions


def generate(rng, n):
    actor = Teacher()
    out = []
    for signal in series(rng, n):
        status = signal
        later = rng.random() < 0.085
        retract = rng.random() < 0.08
        if retract:
            signal = status = "deny"
        if later or retract:
            actor.mood = "neutral"
        if not retract and signal in REQUESTS and rng.random() < 0.54:
            status = rng.choice(AFFECT)
        past = status in AFFECT and rng.random() < 0.26
        old = actor.mood
        if status in AFFECT and not past:
            actor.mood = status
        idx, *tail = actor.label(signal)
        if past:
            actor.mood = old
            tail[0] = OUTPUTS[0].index(old)
        gates = tail[7:]
        gates[INDEX] = float(status in AFFECT and not past)
        out.append((idx, SIGNALS.index(status), later, retract, past, *tail[:7], *gates))
    return out


def run(net, x, a, b):
    state = net.start(x.shape[1])
    output = []
    for sample, mood, boundary in zip(x, a, b, strict=True):
        d = net(sample, state, affect=mood, boundary=boundary)
        output.append(d)
        state = d.mind
    return [torch.stack([getattr(o, k) for o in output]) for k in (*READOUT, "route", "gate")]


def train(steps=2950):
    torch.set_num_threads(1)
    seed = 991379
    rng = random.Random(seed)
    torch.manual_seed(seed)
    net = Revisions()
    state = restore("n1_concurrent")
    keys = net.load_state_dict(state["model"], strict=False)
    if keys.unexpected_keys or not all(k.startswith("temporal.") for k in keys.missing_keys):
        raise ValueError(keys)
    opt = torch.optim.AdamW(
        [
            dict(params=[p for k, p in net.named_parameters() if k.startswith("temporal.")], lr=0.005),
            dict(
                params=[p for k, p in net.named_parameters() if not k.startswith("temporal.")],
                lr=0.00039,
            ),
        ],
        weight_decay=0.004,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000055)
    start = time.monotonic()
    stats = dict(
        steps=steps,
        seed=seed,
        batch=48,
        turns=0,
        boundaries=[0, 0, 0],
        parent=digest(ROOT / "adapters/n1_concurrent.pt"),
        source=digest(ROOT / "revision_train.py"),
        parameters=sum(p.numel() for p in net.parameters()),
        log=[],
    )
    for i in range(1, steps + 1):
        t = rng.choice((7, 9, 11, 13))
        data = torch.tensor([generate(rng, t) for _ in range(48)]).transpose(0, 1)
        signal, feel = F.one_hot(data[:, :, :2].long(), N).float().unbind(2)
        b = data[:, :, 2:5]
        labels = data[:, :, 5:11].long()
        review = data[:, :, 11:12]
        gates = data[:, :, 12:]
        stats["turns"] += 48 * t
        for j, c in enumerate(b.sum((0, 1))):
            stats["boundaries"][j] += int(c)
        noise = F.one_hot(torch.randint(N, (t, 48)), N).float()
        p = torch.rand(t, 48, 1) * 0.23
        x = signal * (1 - p) + noise * p
        p = torch.rand(t, 48, 1) * 0.19
        affect = feel * (1 - p) + x * p
        *scores, mix, g = run(net, x, affect, b)
        losses = [
            F.cross_entropy(z.flatten(0, 1), labels[:, :, j].flatten()) for j, z in enumerate(scores)
        ]
        gate = F.binary_cross_entropy_with_logits(g, gates)
        events = F.binary_cross_entropy_with_logits(
            net.temporal(b), torch.stack((b[:, :, :2].amax(-1), b[:, :, 2]), -1)
        )
        loss = (
            sum(losses)
            + losses[0]
            + 3 * gate
            + 0.20 * F.binary_cross_entropy_with_logits(mix, review)
            + 0.55 * events
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.7, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i == 1 or i % 250 == 0 or i == steps:
            row = dict(
                step=i,
                loss=round(float(loss.detach()), 5),
                accuracy=[
                    round(float((z.argmax(-1) == labels[:, :, j]).float().mean()), 4)
                    for j, z in enumerate(scores)
                ],
                elapsed=round(time.monotonic() - start, 1),
            )
            stats["log"].append(row)
            print(row, flush=True)
    path = ROOT / "adapters/n1_revisions.pt"
    torch.save(dict(model=net.state_dict(), signals=SIGNALS, outputs=OUTPUTS, revision=True), path)
    stats["sha256"] = digest(path)
    (ROOT / "results/train_n1_revisions.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
