"""Remove a correlation between form and recency. Test all discrete combinations of the trained policy."""

import json
import time
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from .attention_plan import AFFINITIES
from .concept_train import ROOT
from .continual import digest
from .form_train import lesson
from .response_form import FORMS, ResponseForm


def catalogue(policy=ResponseForm, rule=lesson):
    LABELS, SUBJECTS, HISTORY = policy.labels, policy.subjects, policy.history
    enc = [{name: i for i, name in enumerate(labels)} for labels in LABELS]
    rows = []
    for q, f, h, r, g, a in product(
        range(len(SUBJECTS)),
        range(len(FORMS)),
        range(len(HISTORY)),
        range(2),
        (1, 8),
        range(len(AFFINITIES)),
    ):
        answer = rule(SUBJECTS[q], FORMS[f], HISTORY[h], AFFINITIES[a], g, r, False)
        rows.append((q, f, h, r, g, a, *[enc[i][v] for i, v in enumerate(answer)]))
    return torch.tensor(rows)


def features(data, train, policy=ResponseForm):
    SUBJECTS, HISTORY = policy.subjects, policy.history
    q, f, h, r, g, a = data[:, :6].T
    size = len(data)
    if train:
        g = torch.where(g == 1, torch.randint(1, 4, (size,)), torch.randint(4, 9, (size,)))
    rel = F.one_hot(a, len(AFFINITIES)).float()
    affinity = 0.69 * rel + 0.31 * torch.rand_like(rel).softmax(1) if train else 0.76 * rel + 0.06
    return (
        F.one_hot(q, len(SUBJECTS)).float(),
        F.one_hot(f, len(FORMS)).float(),
        F.one_hot(h, len(HISTORY)).float(),
        affinity,
        g / 8,
        r.float(),
        torch.zeros(size),
    )


@torch.inference_mode()
def evaluate(net, data):
    wrong = [0, 0, 0]
    exact = uncertain = 0
    for batch in data.split(2048):
        out = net(*features(batch, False, type(net)))
        hit = torch.stack([a.argmax(1) for a in out], 1) == batch[:, 6:]
        uncertain += int((torch.stack([a.softmax(-1).amax(1) for a in out], 1).amin(1) < 0.6).sum())
        exact += int(hit.all(1).sum())
        wrong = [s + t for s, t in zip(wrong, (~hit).sum(0).tolist(), strict=True)]
    return dict(rows=len(data), exact=exact, uncertain=uncertain, wrong=wrong)


def train(
    steps=10400,
    *,
    policy=ResponseForm,
    rule=lesson,
    name="n1_factorial",
    seed=697473,
    source=__file__,
    parent="n1_purpose_form",
):
    LABELS, SUBJECTS, HISTORY = policy.labels, policy.subjects, policy.history
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = policy.load(parent).train() if parent else policy().train()
    net.agenda.requires_grad_(False)
    data = catalogue(policy, rule)
    result = dict(
        seed=seed,
        steps=steps,
        batch=432,
        source=digest(Path(source)),
        trainer=digest(Path(__file__)),
        parent=digest(ROOT / f"adapters/{parent}.pt") if parent else None,
        before=evaluate(net, data),
        log=[],
    )
    print(result, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0013 if parent else 0.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00007)
    begin = time.monotonic()
    on = torch.tensor([LABELS[i].index(v) for i, v in enumerate(("evidence", "replace", "other"))])
    for i in range(1, steps + 1):
        group = data[torch.randint(len(data), (432,))]
        x = features(group, True, policy)
        active = torch.rand(len(group)) < 0.16
        x[-1].copy_(active)
        z = torch.where((active & (group[:, 1] < FORMS.index("casting")))[:, None], on, group[:, 6:])
        out = net(*x)
        loss = sum(F.cross_entropy(a, b) for a, b in zip(out, z.T, strict=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i in (1, steps) or i % 1000 == 0:
            entry = dict(step=i, loss=round(loss.item(), 6), seconds=round(time.monotonic() - begin, 2))
            print(entry, flush=True)
            result["log"].append(entry)
    path = ROOT / f"adapters/{name}.pt"
    torch.save(dict(model=net.state_dict(), labels=(SUBJECTS, FORMS, HISTORY, LABELS)), path)
    result.update(after=evaluate(net.eval(), data), sha256=digest(path))
    print(result["after"], flush=True)
    (ROOT / f"results/train_{name}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    train()
