"""Learn state changes, spontaneous expression and internal attention separately.

All supervision is on simulated episodes. Time scales are curriculum choices,
not measurements of human emotion or a claim of subjective experience.
"""

import json
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .impulse import DIM, NAME, SCHEMA, Impulse


def samples(b):
    r = torch.rand
    selected = torch.randint(0, DIM, (b,))
    salience = r(b, 1) * 0.65 + 0.35
    traces = r(b, DIM) * r(b, 1) * 0.58
    traces.scatter_(1, selected[:, None], salience)
    signals = (traces + r(b, DIM) * 0.12 - 0.06).clamp(0, 1)
    fading = r(b) < 0.08
    signals[fading] = 0.0
    traces[fading] = 0.0
    fresh = (r(b) < 0.17).float()
    sent = (r(b) < 0.12).float() * (1 - fresh)
    previous = r(b, DIM)
    old = traces * (1 - fresh[:, None]) + previous * fresh[:, None]
    age = r(b)
    urge = (0.62 * age + r(b) * 0.54 - 0.04).clamp(0, 1)
    count = torch.randint(1, 5, (b,)).float().masked_fill(r(b) < 0.73, 0.0) / 4
    permitted = (r(b) > 0.16).float()
    occupied = (r(b) < 0.14).float()
    present = (r(b) > 0.06).float()
    dt = (r(b) ** 2 * 106 + 0.05) * (1 - fresh) * (1 - sent)
    info = torch.stack((fresh, sent, count, occupied, permitted, age, present), 1)
    sensors = torch.cat((signals, info), 1)
    state = torch.cat((old, urge[:, None]), 1)
    return sensors, state, dt


def supervise(sensors, previous, dt):
    x = sensors[:, :DIM]
    fresh, feedback, sent, busy, allowed, age, evidence = sensors[:, DIM:].unbind(1)
    old = previous[:, :DIM]
    write = x * 0.94 + old * 0.06
    initial = torch.where(fresh[:, None].bool(), write, old)
    decay = (0.68 + sent[:, None] * 1.8) / (torch.tensor([550.0, 470.0, 620.0, 380.0, 950.0])[None, :])
    affected = initial * torch.exp(-dt[:, None] * decay)
    # Previously acknowledged impulses subside. An additional message may
    # still emerge from a strong invitation or concern, after a longer wait.
    strongest = initial.amax(1)
    target = (0.20 + 0.78 * strongest) * (1 - 0.78 * sent)
    intensity = initial @ torch.tensor([2.2, 1.1, 1.65, 0.58, 0.29])
    rate = (0.28 + intensity) * torch.exp(-sent * 2.4) / 58.0
    p0 = previous[:, -1] * (1 - feedback) * (1 - fresh)
    urge = target + (p0 - target) * torch.exp(-dt * rate)
    peak, goal = affected.max(1)
    speak = (
        (urge + 0.105 * peak + 0.11 * age > 0.77)
        & (peak > 0.43)
        & (allowed > 0.5)
        & (busy < 0.5)
        & (evidence > 0.5)
    )
    speak = speak & (fresh < 0.5) & (feedback < 0.5)
    action = torch.where(speak, goal + 1, 0)
    energy = 0.48 * peak + 0.36 * urge + 0.36 * busy + 0.14 * (1 - age)
    depth = (energy > 0.34).long() + (energy > 0.61).long()
    return torch.cat((affected, urge[:, None]), 1), action, depth, write, target, rate, decay


def train(steps=6800, seed=431784, batch=288):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if report.exists() or dst.exists():
        raise FileExistsError(dst)
    sources = {k: digest(ROOT / k) for k in ("impulse.py", "impulse_fit.py")}
    model = Impulse()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.003, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    start = monotonic()
    records = []
    for i in range(1, steps + 1):
        inputs = samples(batch)
        gold = supervise(*inputs)
        outputs = model(*inputs)
        state, act, depth, write, target, rate, decay = outputs
        losses = [
            40 * F.mse_loss(state, gold[0]),
            F.cross_entropy(act, gold[1]),
            0.18 * F.cross_entropy(depth, gold[2]),
            14 * F.mse_loss(write, gold[3]),
            10 * F.mse_loss(target, gold[4]),
            2.8 * F.mse_loss(rate.log(), gold[5].log()),
            0.7 * F.mse_loss(decay.log(), gold[6].log()),
        ]
        loss = sum(losses)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        if i == 1:
            connected = sum(p.numel() for p in model.parameters() if p.grad is not None)
            nonzero = sum(int(p.grad.count_nonzero()) for p in model.parameters() if p.grad is not None)
        opt.step()
        sched.step()
        if i == 1 or i % 400 == 0:
            with torch.no_grad():
                test = samples(3072)
                expected = supervise(*test)
                prediction = model(*test)
                chosen = prediction[1].argmax(1)
                rec = dict(
                    step=i,
                    elapsed=round(monotonic() - start, 2),
                    loss=round(float(loss), 6),
                    test=len(chosen),
                    correct=int((chosen == expected[1]).sum()),
                    depth=int((prediction[2].argmax(1) == expected[2]).sum()),
                    inappropriate=int(((chosen > 0) & (expected[1] == 0)).sum()),
                    requested=int((expected[1] > 0).sum()),
                    delivered=int((chosen > 0).sum()),
                    mae=round(float((prediction[0] - expected[0]).abs().mean()), 6),
                )
                records.append(rec)
                print(rec, flush=True)
    if any(digest(ROOT / k) != v for k, v in sources.items()):
        raise ValueError("sources changed")
    info = dict(
        steps=steps,
        batch=batch,
        seed=seed,
        connected=connected,
        first_nonzero=nonzero,
        parameters=sum(p.numel() for p in model.parameters()),
        source=sources,
        records=records,
    )
    with dst.open("xb") as f:
        torch.save(dict(model=model.state_dict(), schema=SCHEMA, meta=info), f)
    report.write_text(json.dumps(dict(info, sha256=digest(dst)), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    train()
