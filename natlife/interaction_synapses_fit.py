"""Learn consolidation and reversion from simulated daily feedback.

Each trajectory is one address with at most one independent vote per day.
Training can see the full simulation, while inference receives only a weight
column and elapsed days. No private messages or synthetic chat are loaded.
"""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .interaction_synapses import NAME, VALUES, WIDTH, Synapses


def series(n, columns=10):
    i = torch.arange(columns)
    count = torch.randint(columns + 1, (n, 1))
    alive = i >= columns - count
    mood = torch.randint(2, (n, 1)) * 2 - 1
    signs = mood * torch.where(torch.rand((n, columns)) < torch.rand((n, 1)) * 0.55, -1, 1)
    change = torch.randint(0, columns * 2, (n, 1))
    votes = (signs * torch.where(i >= change, -1, 1) * alive).float()
    gap = torch.randint(1, 6, (n, columns))
    gap[torch.rand(gap.shape) < 0.58] = 1
    rest = torch.where(torch.rand(n) < 0.7, torch.randint(1, 5, (n,)), torch.randint(5, 39, (n,)))
    # Teaching prior: pursue a consistent preference and let old evidence
    # yield to several newly demonstrated choices. Ambiguity defers to
    # the unmodified immediate policy. Follow-ups are separate decisions.
    times = gap.cumsum(1)
    age = times[:, -1:] - times + rest[:, None]
    strength = (votes * torch.exp(-0.105 * (age - 1))).sum(1)
    surprise = votes[:, -1] * strength < 0
    label = torch.where((strength.abs() >= 2.03) & (~surprise), strength.sign(), 0).long() + 1
    return votes, gap, rest, label


def simulate(net, batch):
    votes, gap, rest, _ = batch
    weights = torch.zeros(len(rest), 2, WIDTH)
    for v, g in zip(votes.T, gap.T):
        weights = net.revise(weights, g, v)
    return net(weights, rest)


@torch.inference_mode()
def evaluate(net, n=12000, length=18):
    b = series(n, length)
    p = simulate(net, b).softmax(1)
    conf, pred = p.max(1)
    y = b[-1]
    return dict(
        trials=n,
        max_dates=length,
        exact=int((pred == y).sum()),
        opposite=int(((pred * y == 0) & (pred + y == 2)).sum()),
        cross_table=torch.bincount(3 * y + pred, minlength=9).reshape(3, 3).tolist(),
        confident=int((conf >= 0.94).sum()),
        confident_wrong=int(((conf >= 0.94) & (pred != y)).sum()),
    )


@torch.inference_mode()
def controls(net):
    results = []
    for seq in (
        [],
        [1],
        [1, 1],
        [1, 1, 1],
        [1] * 6,
        [1] * 6 + [-1],
        [1] * 6 + [-1] * 6,
        [1, -1] * 7,
        [-1] * 4,
    ):
        w = torch.zeros(1, 2, WIDTH)
        for v in seq:
            w = net.revise(w, torch.ones(1), torch.tensor([v]))
        results.append(dict(votes=seq, after={d: net.decision(w, d) for d in (1, 3, 7, 14, 24, 45)}))
    return results


def run(seed=312467, steps=5900):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    out = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if out.exists() or report.exists():
        raise FileExistsError(NAME)
    net = Synapses()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00021)
    stats = []
    for step in range(1, steps + 1):
        batch = series(320)
        logits = simulate(net, batch)
        loss = F.cross_entropy(logits, batch[-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 1000 == 0 or step == steps:
            info = dict(step=step, loss=float(loss.detach()), **evaluate(net))
            print(info, flush=True)
            stats.append(info)
    with out.open("xb") as f:
        torch.save(dict(model=net.state_dict(), schema=(WIDTH, VALUES)), f)
    data = dict(
        scope="Synthetic trajectories, learned reference preference only. Not a dialogue accuracy.",
        seed=seed,
        steps=steps,
        batch=320,
        params=sum(p.numel() for p in net.parameters()),
        stats=stats,
        checks=controls(net),
        source={
            x: digest(Path(__file__).with_name(x))
            for x in [Path(__file__).name, "interaction_synapses.py"]
        },
        sha256=digest(out),
    )
    with report.open("x", encoding="utf8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    for row in data["checks"]:
        print(row["votes"], row["after"][1], row["after"][24], flush=True)


if __name__ == "__main__":
    run()
