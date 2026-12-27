"""Train one speaker-and-stage model on matched counterfactual state pairs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_plan import vector
from .stage_view_cases import cases, key
from .stage_view_course import examples, validate
from .stage_view_model import Encoder, NAME, ACTIONS, INTENTS, CONTEXT, SCHEMA, encode


def stamp(h, rows):
    for row in rows:
        h.update((repr(row) + "\n").encode())


def train(tag, seed, steps, batch):
    if not tag.isalnum() or steps < 20 or batch < 4 or batch % 2:
        raise ValueError("bad configuration")
    name = NAME+"_reader_"+tag
    path = ROOT / "adapters" / (name+".pt")
    report = ROOT / "results" / ("train_"+name+".json")
    if report.exists() or path.exists():
        raise FileExistsError(name)
    validate()
    files = {n+".py": digest(ROOT / (n+".py")) for n in (
        "stage_view_model", "stage_view_cases", "stage_view_course", "stage_view_fit",
        "role_goal_plan", "verbatim", "timeline",
    )}
    torch.manual_seed(seed)
    r = Random(seed)
    net = Encoder()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0034, weight_decay=0.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00013)
    deny = {key(t) for t, *_ in cases()}
    counts, seen, start, h, history = Counter(), set(), monotonic(), sha256(), []
    for i in range(1, steps + 1):
        rows = examples(r, batch, deny)
        stamp(h, rows)
        counts.update(k for _, _, k in rows)
        seen.update(key(ex.text) for ex, _, _ in rows)
        tokens = encode([ex.text for ex, _, _ in rows])
        tokens[(torch.rand(tokens.shape) < 0.018) & tokens.ne(0)] = 1
        x, y, b = net(tokens, vector([state for _, state, _ in rows], CONTEXT))
        labels = torch.tensor([INTENTS.index(ex.intent) for ex, _, _ in rows])
        moves = torch.tensor([ACTIONS.index(k) for _, _, k in rows])
        bounds = torch.tensor([ex.spans for ex, _, _ in rows])
        loss = 0.8 * F.cross_entropy(x, labels) + F.cross_entropy(y, moves)
        focus = bounds[:, 0] > 0
        if focus.any():
            loss = loss + 1.15 * F.cross_entropy(b[focus].flatten(0, 1), bounds[focus].flatten())
        loss = loss + 0.12 * F.cross_entropy(b.flatten(0, 1), bounds.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, loss=round(loss.item(), 5), elapsed=round(monotonic()-start, 2)))
            print(name, history[-1], flush=True)
    if any(digest(ROOT / p) != v for p, v in files.items()) or seen & deny:
        raise ValueError("changed data or corpus")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), samples=dict(counts), steps=steps,
                  batch=batch, seed=seed, unique=len(seen), normalized_overlap=sorted(seen & deny),
                  params=sum(p.numel() for p in net.parameters()), sources=files, history=history,
                  row_sha256=h.hexdigest(), scope="Synthetic matched lexical pairs. Each state arm counts separately.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=415698)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--batch", type=int, default=64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(parser.parse_args()))
