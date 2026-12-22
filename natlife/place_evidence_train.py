"""Synthetic contrasts over anonymous keys, sources, quotations and inactive rows."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .place_evidence import ACTIONS, OUTPUT, SCHEMA, VIEWS, Attach, features


def design(g, size):
    same = torch.rand(size, generator=g) > 0.19
    bound = torch.rand(size, generator=g) > 0.25
    person = torch.rand(size, generator=g) > 0.23
    via = torch.rand(size, generator=g) > 0.40
    observer = torch.rand(size, generator=g) > 0.4
    acts = torch.randint(1, len(ACTIONS), (size,), generator=g)
    roles = torch.randint(0, len(VIEWS), (size,), generator=g)
    active = torch.rand(size, generator=g) < 0.3
    roles = torch.where(active, torch.full_like(roles, VIEWS.index("believed")), roles)
    mask = torch.rand(size, generator=g) < 0.26
    acts = torch.where(mask, torch.full_like(acts, ACTIONS.index("assert")), acts)

    def query(*names):
        return torch.stack([acts.eq(ACTIONS.index(k)) for k in names]).any(0)

    def status(*names):
        return torch.stack([roles.eq(VIEWS.index(k)) for k in names]).any(0)

    selected = torch.zeros_like(acts)
    view = query("assert", "truth", "contrast")
    verified = status("established", "attributed")
    thought = status("believed") & bound & person
    from_others = status("hearsay") & bound
    selected[verified & view] = OUTPUT.index("direct")
    selected[verified & query("agent") & observer] = OUTPUT.index("witness")
    selected[thought & (view | query("belief", "holder"))] = OUTPUT.index("mind")
    selected[(thought | from_others) & via & query("relayers", "outer", "nearest")] = OUTPUT.index("via")
    selected[from_others & (view | query("rumour"))] = OUTPUT.index("unconfirmed")
    selected[status("hypothetical") & (view | query("possible"))] = OUTPUT.index("possible")
    selected[status("negative") & (view | query("rejected"))] = OUTPUT.index("negative")
    selected[~same] = 0
    return features(acts, roles, torch.stack((same, bound, person, via, observer), -1)), selected


def train():
    target = ROOT / "adapters" / "n1_evidence_role.pt"
    if target.exists():
        raise FileExistsError(target)
    torch.set_num_threads(1)
    torch.manual_seed(875283)
    net = Attach()
    opt = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.006)
    weights = torch.tensor([0.12] + [1.0] * (len(OUTPUT) - 1))
    g = torch.Generator().manual_seed(223812)
    for _ in range(2200):
        x, y = design(g, 384)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(net(x), y, weight=weights).backward()
        opt.step()
    net.eval()
    n = 48000
    x, y = design(torch.Generator().manual_seed(3227761), n)
    results = {}
    with torch.no_grad():
        for label, off in (
            ("intact", slice(0, 0)),
            ("no_intent", slice(0, len(ACTIONS))),
            ("no_status", slice(len(ACTIONS), len(ACTIONS) + len(VIEWS))),
            ("no_binding", slice(-5, None)),
        ):
            inputs = x.clone()
            inputs[:, off] = 0
            p, j = net(inputs).softmax(-1).max(-1)
            chosen = j.masked_fill(p < 0.78, 0)
            results[label] = {
                "exact": int(chosen.eq(y).sum()),
                "positives": int(y.ne(0).sum()),
                "correct_positive": int((y.ne(0) & y.eq(chosen)).sum()),
                "false_positive": int((y.eq(0) & chosen.ne(0)).sum()),
            }
    torch.save(dict(schema=SCHEMA, model=net.state_dict()), target)
    report = dict(
        n=n,
        results=results,
        steps=2200,
        seed=875283,
        trainable=sum(p.numel() for p in net.parameters()),
        sha256=digest(target),
        source=digest(Path(__file__)),
        scope="Anonymous role assignments on held-out draws of the teaching distribution. No language inputs.",
    )
    (ROOT / "results" / "train_n1_evidence_role.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report, flush=True)


if __name__ == "__main__":
    train()
