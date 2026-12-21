"""Learn a local update rule from delayed agreement on hidden-state streams.

Each synthetic object has an unobserved volatility and a current value. The
optimization target comes from a later simulated encounter, never a prescribed
learning rate, weight norm or number of votes. No teacher sentences or profiles.
"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .imprint import Imprint


def sample(n, steps, gen):
    def u(*shape):
        return torch.rand(*shape, generator=gen)

    stable = u(n) < 0.57
    # Half-life of volatile attributes is measured in days. Some of those
    # attributes are still stable across neighbouring observations.
    hazard = torch.where(stable, 0.0008 + 0.004 * u(n), 0.055 + 0.36 * u(n))
    quality = u(n)
    gap = 1 + (u(steps, n).pow(2.3) * 21).floor()
    traffic = (u(steps, n).pow(3) * 400).floor()
    impact = u(steps, n)
    confidence = (0.56 + 0.43 * (0.5 * quality + 0.5 * u(steps, n))).clamp_max(0.999)
    value = torch.zeros(n, dtype=torch.long)
    values = []
    truth = []
    for i in range(steps):
        turnover = 1 - torch.exp(-hazard * gap[i])
        value = value + (u(n) < turnover).long()
        # A misread observation is independent of the true trajectory.
        observed = torch.where(u(n) < confidence[i], value, -1 - (u(n) * 5).long())
        values.append(observed)
        delay = 3 + (u(n) * 10).floor()
        future = value + (u(n) < 1 - torch.exp(-hazard * delay)).long()
        truth.append((observed == future).float())
    return torch.stack(values), gap, impact, confidence, traffic, torch.stack(truth)


def scan(model, batch, without=""):
    values, gaps, impact, conf, traffic, y = batch
    w = torch.zeros_like(y[0])
    count = torch.zeros_like(w)
    conflict = torch.zeros_like(w)
    weights, lengths = [], []
    for i, v in enumerate(values):
        if i:
            agree = (v == values[i - 1]).float()
            w = w * agree
            count = count * agree
            conflict = torch.where(agree.bool(), conflict, torch.ones_like(conflict))
        known = count > 0
        gap = gaps[i] * known
        burden = traffic[i] * known
        if without == "prior":
            w = w * 0
        if without == "history":
            w, count, gap, conflict, burden = (a * 0 for a in (w, count, gap, conflict, burden))
        if without == "confidence":
            reliability = torch.ones_like(conf[i]) * 0.78
        else:
            reliability = conf[i]
        w, _, _ = model(w, count, gap, impact[i], reliability, conflict, burden)
        count = count + 1
        weights.append(w)
        lengths.append(count)
    return torch.stack(weights), torch.stack(lengths), y


def stats(p, n, y):
    mask = (p >= 0.80) & (n >= 3)
    return dict(
        brier=round(float((p - y).square().mean()), 6),
        mean=round(float(p.mean()), 5),
        observed=round(float(y.mean()), 5),
        accepted=int(mask.sum()),
        agreement=round(float(y[mask].mean()), 5) if mask.any() else None,
        eligible=int((n >= 3).sum()),
        missed=int(((n >= 3) & (p < 0.8) & y.bool()).sum()),
    )


def train(steps=2200):
    if (ROOT / "adapters/n1_incremental.pt").exists():
        raise FileExistsError("n1_incremental")
    torch.manual_seed(25712)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(72991)
    model = Imprint()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0003)
    for i in range(steps):
        p, _, truth = scan(model, sample(224, 9, gen))
        loss = F.binary_cross_entropy(p.clamp(1e-5, 1 - 1e-5), truth)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        sch.step()
        if i % 400 == 0:
            print(i, round(float(loss.detach()), 5), flush=True)
    model.eval()
    with torch.inference_mode():
        batch = sample(20000, 12, torch.Generator().manual_seed(481117))
        result = {
            k or "full": stats(*scan(model, batch, k)) for k in ("", "history", "prior", "confidence")
        }
        tracks = {}
        for label, params in (
            ("confident", (0.99, 3, 0)),
            ("uncertain", (0.58, 3, 0)),
            ("sparse", (0.98, 24, 250)),
        ):
            conf, gap, traffic = params
            w = torch.zeros(())
            seq = []
            for i in range(6):
                w, _, _ = model(
                    w,
                    *[
                        torch.tensor(float(v))
                        for v in (i, gap if i else 0, 0.2, conf, 0, traffic if i else 0)
                    ],
                )
                seq.append(round(float(w), 5))
            tracks[label] = seq
    path = ROOT / "adapters/n1_incremental.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.save(dict(schema=1, model=model.state_dict()), path)
    info = dict(
        streams=steps * 224,
        steps=steps,
        observations=steps * 224 * 9,
        validation=20000 * 12,
        scope="Synthetic stochastic changes, measured at a later date. Related samples within streams. No text or profiles.",
        source=digest(Path(__file__)),
        model=digest(ROOT / "imprint.py"),
        sha256=digest(path),
        params=sum(t.numel() for t in model.parameters()),
        results=result,
        traces=tracks,
    )
    (ROOT / "results/train_n1_incremental.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )
    print(result, tracks, flush=True)


if __name__ == "__main__":
    train()
