"""Counterfactual timelines for anonymous sources. Teaching rules live only here."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .claims_dynamics import MODES, VIEWS, Dynamics, signals
from .concept_train import ROOT
from .continual import digest


def examples(g, count, length, values):
    kinds = torch.randint(len(MODES), (count, length), generator=g)
    # A higher proportion of non-verified events creates long simultaneous alternatives.
    substitutions = torch.randint(3, 6, (count, length), generator=g)
    kinds = torch.where(torch.rand(count, length, generator=g) < 0.25, substitutions, kinds)
    ids = torch.randint(values, (count, length), generator=g)
    x = signals(kinds, ids)
    # Generate a directional target without using any lexical content or addresses.
    newer = x[-1].bool()
    match = x[1].bool()

    def is_(name):
        return kinds.eq(MODES.index(name))

    initial = torch.tensor(
        [
            VIEWS.index(k)
            for k in (
                "attributed",
                "established",
                "established",
                "hypothetical",
                "hearsay",
                "speculative",
                "negative",
                "withdrawn",
                "believed",
            )
        ]
    )[kinds]
    prior_fact = (is_("statement") | is_("verified") | is_("corrected"))[:, :, None]
    denied = is_("deny")[:, None, :]
    correction = (is_("verified") | is_("corrected"))[:, None, :]
    later_report = is_("statement")[:, None, :]
    # Confirmations replace conflicting assertions only. They leave a past counterfactual,
    # an old belief and a quotation retrievable in their own modality.
    supersede = correction & ~match & (prior_fact | is_("withdraw")[:, :, None])
    negate = denied & match & prior_fact
    restore = (correction | later_report) & match & is_("deny")[:, :, None]
    reset = is_("withdraw")[:, None, :]
    suppressed = (newer & (supersede | negate | reset | restore)).any(-1)
    return x, initial.masked_fill(suppressed, VIEWS.index("inactive"))


@torch.inference_mode()
def verify(net, seed):
    g = torch.Generator().manual_seed(seed)
    result = {}
    for n in (1, 4, 10, 16, 26):
        total = 0
        labels = 0
        correct = {"full": 0, "no_order": 0, "no_value": 0, "no_type": 0}
        for _ in range(12):
            x, y = examples(g, 80, n, 6)
            total += y.numel()
            for study, k in (("full", None), ("no_order", 2), ("no_value", 1), ("no_type", 0)):
                inputs = list(x)
                if k is not None:
                    inputs[k] = torch.zeros_like(x[k])
                ok = net(*inputs).argmax(-1).eq(y)
                if k is None:
                    labels += int(ok.sum())
                correct[study] += int(ok.all(1).sum())
        result[n] = dict(timelines=960, all_correct=correct, rows=total, row_correct=labels)
    return result


def train(name, steps, seed):
    if not name.startswith("n1_commitments") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    path = ROOT / "adapters" / (name + ".pt")
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed + 1)
    model = Dynamics()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008)
    for step in range(steps):
        x, y = examples(g, 96, 2 + step % 8, 4)
        scores = model(*x)
        loss = F.cross_entropy(scores.flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 400 == 0:
            print(step, round(float(loss.detach()), 6), flush=True)
    stats = verify(model.eval(), seed + 711)
    torch.save(dict(schema=(MODES, VIEWS), model=model.state_dict()), path)
    report = dict(
        name=name,
        steps=steps,
        batch=96,
        seed=seed,
        parameters=sum(p.numel() for p in model.parameters()),
        sha256=digest(path),
        sources={p.name: digest(p) for p in (Path(__file__), ROOT / "claims_dynamics.py")},
        diagnostic=stats,
        scope="Compare learned retention decisions to a synthetic temporal reference. Training lengths 2 to 9. Gold event types and anonymized equality classes, no language or profile data.",
    )
    (ROOT / "results" / ("train_" + name + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_commitments")
    p.add_argument("--seed", type=int, default=772398)
    p.add_argument("--steps", type=int, default=2200)
    train(**vars(p.parse_args()))
