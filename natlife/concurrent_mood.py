"""Learn to keep an emotional observation while complying with a separate request."""

import json
import random
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .deliberation_train import AFFECT, OUTPUTS, Teacher, series
from .dialogue_state import SIGNALS, TRACKS, Deliberation, N
from .neural_dialogue import restore

READOUT = ("mood", "role", "style", "move", "channel", "evidence")
REQUESTS = ("listen", "advice", "companion", "silence", "self_feel", "understand", "affection", "deny")
INDEX = TRACKS.index("affect")


def trajectory(rng, size):
    actor = Teacher()
    rows = []
    for signal in series(rng, size):
        # Only one tick. The two observations may have different labels.
        state = signal
        if signal in REQUESTS and rng.random() < 0.57:
            state = rng.choice(AFFECT)
            actor.mood = state
        idx, *tail = actor.label(signal)
        gates = tail[7:]
        gates[INDEX] = float(state in AFFECT)
        rows.append((idx, SIGNALS.index(state), *tail[:7], *gates))
    return rows


def batch(rng, n, steps):
    raw = torch.tensor([trajectory(rng, steps) for _ in range(n)]).transpose(0, 1)
    x = F.one_hot(raw[:, :, :2].long(), N).float()
    return x[:, :, 0], x[:, :, 1], raw[:, :, 2:8].long(), raw[:, :, 8:9], raw[:, :, 9:]


def simulate(net, x, affect):
    state = net.start(x.shape[1])
    results = []
    for signal, feeling in zip(x, affect, strict=True):
        result = net(signal, state, affect=feeling)
        results.append(result)
        state = result.mind
    return [torch.stack([getattr(o, k) for o in results]) for k in (*READOUT, "route", "gate")]


def train(steps=2800, threads=1):
    torch.set_num_threads(threads)
    seed = 83191
    torch.manual_seed(seed)
    rng = random.Random(seed)
    name = "n1_concurrent"
    model = Deliberation()
    old = restore("n1_mind")
    if old["outputs"] != OUTPUTS or old["signals"] != SIGNALS:
        raise ValueError("different labels")
    model.load_state_dict(old["model"])
    report = dict(
        steps=steps,
        batch=48,
        turns=0,
        simultaneous=0,
        seed=seed,
        threads=threads,
        parent=digest(ROOT / "adapters/n1_mind.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        lesson=digest(ROOT / "concurrent_mood.py"),
        log=[],
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.00082, weight_decay=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00009)
    start = time.monotonic()
    for i in range(1, steps + 1):
        size = rng.choice((7, 9, 12, 15))
        signal, affect, labels, review, gates = batch(rng, 48, size)
        report["turns"] += size * 48
        report["simultaneous"] += int((signal.argmax(-1) != affect.argmax(-1)).sum())
        mix = 0.25 * torch.rand(size, 48, 1)
        noisy = F.one_hot(torch.randint(N, (size, 48)), N).float()
        x = signal * (1 - mix) + mix * noisy
        level = 0.25 * torch.rand(size, 48, 1)
        feeling = affect * (1 - level) + level * x
        *scores, p, g = simulate(model, x, feeling)
        losses = [
            F.cross_entropy(s.flatten(0, 1), labels[:, :, j].flatten()) for j, s in enumerate(scores)
        ]
        loss = (
            sum(losses)
            + losses[0]
            + 3 * F.binary_cross_entropy_with_logits(g, gates)
            + 0.20 * F.binary_cross_entropy_with_logits(p, review)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.7, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i == 1 or i % 200 == 0:
            acc = [
                round(float((s.argmax(-1) == labels[:, :, j]).float().mean()), 4)
                for j, s in enumerate(scores)
            ]
            record = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 1),
                loss=round(float(loss.detach()), 5),
                accuracy=acc,
            )
            report["log"].append(record)
            print(record, flush=True)
    path = ROOT / "adapters" / (name + ".pt")
    tmp = path.with_suffix(".pending")
    torch.save(dict(model=model.state_dict(), signals=SIGNALS, outputs=OUTPUTS), tmp)
    tmp.replace(path)
    report["sha256"] = digest(path)
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    train()
