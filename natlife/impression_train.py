"""Teach a recurrent transfer function using synthetic event streams independent of the chat probes."""

import json
import time

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .impression_model import ACTS, MOODS, REGISTERS, SELF, Imprint, N, features


def batch(size):
    mood = torch.randint(0, len(MOODS), (size,))
    mood[torch.rand(size) < 0.43] = 0
    action = torch.randint(0, len(ACTS), (size,))
    role = torch.rand(size) < 0.28
    lag = torch.randint(0, 3, (size,))
    lag[torch.rand(size) < 0.4] = 0
    back = torch.rand(size) < 0.24
    occupied = torch.rand(size, N) > 0.4
    idle = action == ACTS.index("idle")
    mood[idle] = 0
    role[idle] = False
    x = features(mood, action, role, lag, back, occupied)
    # Donors: persistent rows, fresh personal impression, performed role,
    # current disposition, and empty. A question never emits a fresh personal impression.
    target = torch.arange(N).repeat(size, 1)
    clear = N + 3
    target[lag != 0, 3] = clear
    target[lag == 1, 4] = 3
    target[lag == 2, 4] = clear
    observe = mood != 0
    denial = (action == ACTS.index("deny")) & ~observe
    target[denial, :5] = clear
    target[observe & ~back, 2] = 0
    target[observe & (~back | ~occupied[:, 0]), 0] = N
    target[observe & ~occupied[:, 1], 1] = N
    target[observe & ~back, 3] = N
    target[observe & back, 4] = N
    target[role, 5] = N + 1
    affect = torch.tensor([0, 1, 1, 1, 1, 2, 4])[mood]
    concern = (action == ACTS.index("listen")) | (action == ACTS.index("task_fail"))
    caution = (
        (action == ACTS.index("advice"))
        | (action == ACTS.index("task_start"))
        | (action == ACTS.index("correct"))
        | denial
    )
    affect[(~observe) & concern] = 1
    affect[(~observe) & (action == ACTS.index("task_done"))] = 4
    affect[caution] = 3
    target[affect > 0, 6] = N + 2
    # Simulated forgetting pressure. Learn per-unit rates separately from source selection.
    time_rate = torch.tensor([0.079, 0.069, 0.105, 0.075, 0.075, 0.049, 0.47]).expand(size, -1)
    interference = (
        torch.tensor([0.008, 0.005, 0.013, 0.006, 0.006, 0.004, 0.082]).expand(size, -1).clone()
    )
    interference[(mood != 0), :5] *= 1.65
    interference[(action == ACTS.index("task_fail")) | (action == ACTS.index("task_start")), 6] *= 1.35
    return x, target, affect, torch.stack([time_rate, interference], dim=2)


def train(steps=4800):
    seed = 94217
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Imprint()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0038, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00035)
    start = time.monotonic()
    info = dict(
        steps=steps,
        batch=160,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        log=[],
        model=digest(ROOT / "impression_model.py"),
        source=digest(ROOT / "impression_train.py"),
    )
    for step in range(1, steps + 1):
        x, target, mood, rate = batch(160)
        gate, style, r = net(x)
        loss = (
            F.cross_entropy(gate.transpose(1, 2), target)
            + 0.35 * F.cross_entropy(style, mood)
            + 0.18 * F.mse_loss(r.log(), rate.log())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 600 == 0 or step == 1:
            row = dict(
                step=step,
                loss=round(float(loss.detach()), 7),
                correct=int((gate.argmax(-1) == target).all(1).sum()),
                elapsed=round(time.monotonic() - start, 1),
            )
            info["log"].append(row)
            print(row, flush=True)
    save = ROOT / "adapters/n1_imprint.pt"
    torch.save(
        dict(model=net.state_dict(), registers=REGISTERS, feelings=MOODS, acts=ACTS, responses=SELF),
        save,
    )
    info["sha256"] = digest(save)
    (ROOT / "results/train_n1_imprint.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    train()
