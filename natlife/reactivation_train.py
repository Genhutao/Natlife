"""Learning a small retrieval gate using transient spreading activation.

Synthetic study task, not a biological model. A cue can rescue ambiguous
addressing when a neighbour provides corroboration. Older, less distinctive
events and interference weaken access, including on the effortful read.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .growth_graph import Q, R, signals
from .growth_language import EDGES, QUESTIONS
from .reactivation import FIELDS, MAX_STEPS, Reinstater, neighbourhood


def study(g, b, n):
    def draw(*shape):
        return torch.rand(shape or (b, n), generator=g)

    def index(k):
        return torch.randint(k, (b, n), generator=g)

    s = index(n + 5)
    v = index(n + 5)
    k = index(R)
    # Every training trajectory has a connected root, randomly revised or lost.
    u = torch.arange(5)
    s[:, :5] = u
    v[:, :5] = u + 1
    k[:, :4] = 0
    k[:, 4] = 1
    order = draw().argsort(-1)
    s, v, k = (t.gather(1, order) for t in (s, v, k))
    valid = (draw() > 0.11) & (s != v)
    age = torch.floor(36 * draw() ** 1.8).sort(-1, descending=True).values
    impact = draw() ** 2
    effort = draw(b, 1)
    query = torch.randint(Q, (b,), generator=g)
    x = signals(s, v, k, query, torch.zeros(b, dtype=torch.long), age, impact, valid)
    eq = (v[:, :, None] == v[:, None, :]).float()
    f, links, mask = neighbourhood(x, eq, effort)
    root, age, marked, prior, later, shared, clutter, energy = f[:, :, -len(FIELDS) :].unbind(-1)
    # A latent, finite stimulus travels forward from the cue. Nearby,
    # independently available memories send back a bounded confirmation.
    related = (links.sum(-1) > 0).float()
    changed = 1 - later
    available = (1.0 - 0.68 * age + 0.41 * marked).clamp(0, 1) * changed * mask
    activation = torch.zeros_like(root)
    reinforcement = torch.zeros_like(root)
    history = []
    for t in range(MAX_STEPS):
        incoming = links.transpose(1, 2) @ (activation * available).unsqueeze(-1)
        echo = links @ ((0.50 + 0.50 * activation) * available).unsqueeze(-1)
        route = (root + incoming.squeeze(-1) * 0.87).clamp(0, 1)
        activation = torch.maximum(activation, route * changed)
        support = (0.27 * related + 0.55 * echo.squeeze(-1) + 0.50 * shared).clamp(0, 1)
        sustained = (
            (0.22 + 0.78 * energy) * activation * (1 - 0.62 * clutter) * (1 - 0.55 * age).clamp_min(0)
        )
        impulse = (0.093 + 0.35 * support + 0.11 * prior) * sustained
        reinforcement = reinforcement + (1 - reinforcement) * impulse
        history.append(reinforcement * mask)
    return (f, links, mask), torch.stack(history, 1)


@torch.no_grad()
def measure(net, seed):
    g = torch.Generator().manual_seed(seed)
    totals = {}
    for n in (12, 26, 64):
        (f, link, mask), y = study(g, 212, n)
        reach = y[:, -1] > 0.04
        for arm in ("complete", "no_link", "no_cue", "low_effort", "one_pass"):
            z = f.clone()
            if arm == "no_cue":
                z[:, :, -len(FIELDS)] = 0
            if arm == "low_effort":
                z[:, :, -1] = 0.05
            value = net(z, link if arm != "no_link" else link * 0, mask).sigmoid()
            if arm == "one_pass":
                value = value[:, :1].expand_as(value)
            err = (value - y).abs()[:, -1]
            totals[f"{n}_{arm}"] = dict(
                n=int(reach.sum()),
                mae=round(float(err[reach].mean()), 6),
                residual=round(float(value[:, -1][~reach & mask.bool()].mean()), 6),
            )
    return totals


def run(name, steps, seed):
    if not name.startswith("n1_reinstate") or not name.replace("_", "").isalnum():
        raise ValueError("bad model name")
    dest = ROOT / "adapters" / (name + ".pt")
    if dest.exists():
        raise FileExistsError(dest)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Reinstater()
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0028, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00022)
    stats = dict(
        steps=steps,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        batch=72,
        scope="Synthetic gain under cue propagation. No natural-language examples, user text, source IDs, future events or weights of the answer decoder.",
        source={p.name: digest(p) for p in (Path(__file__), ROOT / "reactivation.py")},
        log=[],
    )
    start = time.monotonic()
    for i in range(1, steps + 1):
        x, y = study(g, 72, (10, 12, 16, 21, 14)[i % 5])
        z = net(*x)
        weights = x[2][:, None] * (0.24 + 3.5 * (y > 0.025).float())
        loss = (
            weights * F.binary_cross_entropy_with_logits(z, y, reduction="none")
        ).sum() / weights.sum()
        loss = loss + 2.4 * ((z.sigmoid() - y).square() * weights).sum() / weights.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.6, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if i == 1 or i % 250 == 0 or i == steps:
            record = dict(
                step=i,
                elapsed=round(time.monotonic() - start, 2),
                mae=round(float((z.detach().sigmoid() - y).abs()[y > 0.025].mean()), 6),
            )
            print(record, flush=True)
            stats["log"].append(record)
    stats["test"] = measure(net.eval(), seed + 18421)
    print(stats["test"], flush=True)
    tmp = dest.with_suffix(".partial")
    torch.save(dict(model=net.state_dict(), schema=(FIELDS, QUESTIONS, EDGES, MAX_STEPS)), tmp)
    tmp.replace(dest)
    stats["sha256"] = digest(dest)
    (ROOT / "results" / f"train_{name}.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_reinstate")
    p.add_argument("--steps", type=int, default=2600)
    p.add_argument("--seed", type=int, default=25172)
    run(**vars(p.parse_args()))
