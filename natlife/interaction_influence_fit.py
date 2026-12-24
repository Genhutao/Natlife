"""Synthetic teaching examples for combining delayed and immediate feedback."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .interaction_influence import ACTS, FEATURES, NAME, SCHEMA, Influence


def sample(n):
    a = torch.randint(len(ACTS), (n,))
    a[torch.rand(n) < 0.62] = ACTS.index("plain")
    f = torch.rand(n, len(FEATURES))
    for k in ("strict", "missing", "pending", "occupation", "repeat", "previous_no", "previous_yes"):
        f[:, FEATURES.index(k)] = (torch.rand(n) < 0.087).float()

    def val(k):
        return f[:, FEATURES.index(k)]

    val("concern").square_()
    explicit = torch.rand(n) < 0.2
    eligible = torch.rand(n) < 0.85
    repair = torch.rand(n) ** 3
    extras = torch.stack(
        [explicit.float(), eligible.float(), 0.94 + 0.06 * torch.rand(n), torch.rand(n), repair], 1
    )
    x = torch.cat([F.one_hot(a, len(ACTS)), f, extras], 1)
    # The training prior yields to local stakes, current speech and a
    # pending repair. It cannot see any word or arithmetic expression.
    fresh = ~f[
        :,
        [
            FEATURES.index(k)
            for k in ("strict", "missing", "pending", "occupation", "repeat", "previous_no")
        ],
    ].bool().any(1)
    y = (
        (a == ACTS.index("plain"))
        & fresh
        & eligible
        & ~explicit
        & (val("concern") < 0.35)
        & (repair < 0.45)
    )
    return x, y.float()


def run(seed=534199):
    out = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if out.exists() or report.exists():
        raise FileExistsError(NAME)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = Influence()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(4000):
        x, y = sample(512)
        loss = F.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.inference_mode():
        x, y = sample(60000)
        p = net(x).sigmoid()
        pred = p >= 0.9
        stats = dict(
            n=len(y),
            used=int(pred.sum()),
            target=int(y.sum()),
            false_positive=int((pred & ~y.bool()).sum()),
            false_negative=int((~pred & y.bool()).sum()),
        )
    print(stats)
    with out.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    with report.open("x", encoding="utf-8") as f:
        f.write(
            json.dumps(
                dict(
                    scope="Synthetic influence target, not a test of free conversation.",
                    seed=seed,
                    steps=4000,
                    batch=512,
                    stats=stats,
                    source={
                        k: digest(ROOT / k) for k in (Path(__file__).name, "interaction_influence.py")
                    },
                    sha256=digest(out),
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    run()
