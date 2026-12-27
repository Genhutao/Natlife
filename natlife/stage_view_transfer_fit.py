"""Refine an existing reader on interleaved original and expanded utterances."""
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
from .stage_view_fit import stamp
from .stage_view_more import examples
from .stage_view_model import ACTIONS, CONTEXT, INTENTS, NAME, SCHEMA, Encoder, encode


def train(tag, seed, steps, batch, parent):
    if (not tag.isalnum() or not parent.isalnum() or tag == parent
            or steps < 20 or batch < 4 or batch % 2):
        raise ValueError("bad configuration")
    name = NAME+"_reader_"+tag
    path = ROOT / "adapters" / (name+".pt")
    report = ROOT / "results" / ("train_"+name+".json")
    if report.exists() or path.exists():
        raise FileExistsError(name)
    base = NAME+"_reader_"+parent
    old = json.loads((ROOT / "results" / ("train_"+base+".json")).read_text("utf8"))
    start_from = ROOT / "adapters" / (base+".pt")
    files = {n+".py": digest(ROOT / (n+".py")) for n in (
        "stage_view_model", "stage_view_cases", "stage_view_course", "stage_view_fit",
        "stage_view_more", "stage_view_transfer_fit", "role_goal_plan", "verbatim", "timeline",
    )}
    if digest(start_from) != old["sha256"] or any(files.get(f) != h for f, h in old["sources"].items()):
        raise ValueError("changed parent, features or original course")
    state = torch.load(start_from, map_location="cpu", weights_only=True)
    if state["schema"] != SCHEMA:
        raise ValueError("incompatible parent")
    torch.manual_seed(seed)
    r = Random(seed)
    net = Encoder()
    net.load_state_dict(state["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=.00145, weight_decay=.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00008)
    deny = {key(t) for t, *_ in cases()}
    counts, seen, start, h, history = Counter(), set(), monotonic(), sha256(), []
    for i in range(1, steps + 1):
        rows = examples(r, batch, deny)
        stamp(h, rows)
        counts.update(k for _, _, k in rows)
        seen.update(key(ex.text) for ex, _, _ in rows)
        tokens = encode([ex.text for ex, _, _ in rows])
        tokens[(torch.rand(tokens.shape) < .014) & tokens.ne(0)] = 1
        x, y, b = net(tokens, vector([s for _, s, _ in rows], CONTEXT))
        labels = torch.tensor([INTENTS.index(ex.intent) for ex, _, _ in rows])
        moves = torch.tensor([ACTIONS.index(k) for _, _, k in rows])
        bounds = torch.tensor([ex.spans for ex, _, _ in rows])
        loss = .8 * F.cross_entropy(x, labels) + F.cross_entropy(y, moves)
        focus = bounds[:, 0] > 0
        if focus.any():
            loss = loss + 1.15 * F.cross_entropy(b[focus].flatten(0, 1), bounds[focus].flatten())
        loss = loss + .12 * F.cross_entropy(b.flatten(0, 1), bounds.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, loss=round(loss.item(), 5), elapsed=round(monotonic()-start, 2)))
            print(name, history[-1], flush=True)
    if any(digest(ROOT / p) != v for p, v in files.items()) or seen & deny or digest(start_from) != old["sha256"]:
        raise ValueError("changed data, parent or corpus")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), parent=base, parent_sha256=old["sha256"],
                  samples=dict(counts), steps=steps, batch=batch, seed=seed, unique=len(seen),
                  normalized_overlap=sorted(seen & deny), params=sum(p.numel() for p in net.parameters()),
                  sources=files, history=history, row_sha256=h.hexdigest(),
                  scope="Mixed continuation. State pairs count as two arms. The 128 excluded items informed curriculum design.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=415699)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--parent", default="a")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(parser.parse_args()))
