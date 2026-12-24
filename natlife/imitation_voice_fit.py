"""Memorization check for the character output cells."""

import json
from itertools import product
from pathlib import Path

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .imitation_session import NAME, SCHEMA, Voice
from .role_goal_plan import vector


def examples():
    for k in product(*SCHEMA):
        action, sound, v = k
        j = SCHEMA[-1].index(v)
        if action == "stop":
            line = ("好，我停。", "嗯，不叫了。", "好，先安静一下。")[j]
        else:
            atom = dict(meow="喵", bark="汪", quack="嘎")[sound]
            n = SCHEMA[0].index(action) + 1
            line = ("、", "，", "～")[j].join([atom] * n) + ("～", "！", "。")[j]
        yield k, line


def run(seed=570913):
    dst = ROOT / "adapters" / (NAME + ".pt")
    report = ROOT / "results" / ("train_" + NAME + ".json")
    if dst.exists() or report.exists():
        raise FileExistsError(dst)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rows = list(examples())
    width = max(len(t) for k, t in rows) + 1
    vocab = ("", *sorted(set("".join(t for k, t in rows))))
    features = vector([k for k, t in rows], SCHEMA)
    y = torch.tensor([[vocab.index(c) for c in t] + [0] * (width - len(t)) for k, t in rows])
    m = Voice(SCHEMA, width, vocab)
    opt = torch.optim.AdamW(m.parameters(), lr=0.006)
    for step in range(1, 1101):
        loss = F.cross_entropy(m(features).transpose(1, 2), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 and float(loss.detach()) < 0.001 and all(m.spell(k) == t for k, t in rows):
            break
    assert all(m.spell(k) == t for k, t in rows)
    with dst.open("xb") as f:
        torch.save(dict(model=m.state_dict(), schema=SCHEMA, dictionary=(width, vocab)), f)
    model = Voice.load()
    assert all(model.spell(k) == t for k, t in rows)
    info = dict(
        scope="Trained text forms only",
        training=len(rows),
        exact=len(rows),
        steps=step,
        seed=seed,
        parameters=sum(p.numel() for p in m.parameters()),
        sha256=digest(dst),
        sources={
            f: digest(ROOT / f)
            for f in (Path(__file__).name, "imitation_session.py", "role_goal_plan.py")
        },
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(step, len(rows))


if __name__ == "__main__":
    run()
