"""Continue a frozen lineage while retaining a verified training and checkpoint chain."""
from collections import Counter
from hashlib import sha256
from importlib import import_module
import argparse
import json
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .role_goal_plan import vector
from .stage_view_fit import stamp
from .stage_view_model import ACTIONS, CONTEXT, INTENTS, NAME, SCHEMA, Encoder, encode


def loss_for(net, rows):
    tokens = encode([ex.text for ex, _, _ in rows])
    tokens[(torch.rand(tokens.shape) < .012) & tokens.ne(0)] = 1
    x, y, b = net(tokens, vector([s for _, s, _ in rows], CONTEXT))
    labels = torch.tensor([INTENTS.index(ex.intent) for ex, _, _ in rows])
    moves = torch.tensor([ACTIONS.index(k) for _, _, k in rows])
    bounds = torch.tensor([ex.spans for ex, _, _ in rows])
    loss = .8 * F.cross_entropy(x, labels) + F.cross_entropy(y, moves)
    focus = bounds[:, 0] > 0
    if focus.any():
        loss = loss + 1.20 * F.cross_entropy(b[focus].flatten(0, 1), bounds[focus].flatten())
    return loss + .12 * F.cross_entropy(b.flatten(0, 1), bounds.flatten())


def train(tag, seed, steps, batch, parent, course, rate):
    if (not all(t.isalnum() for t in (tag, parent, course)) or tag == parent
            or steps < 20 or batch < 4 or batch % 4 or not 0 < rate <= .005):
        raise ValueError("bad configuration")
    name = NAME+"_reader_"+tag
    path = ROOT / "adapters" / (name+".pt")
    report = ROOT / "results" / ("train_"+name+".json")
    if report.exists() or path.exists():
        raise FileExistsError(name)
    base = NAME+"_reader_"+parent
    old = json.loads((ROOT / "results" / ("train_"+base+".json")).read_text("utf8"))
    start_from = ROOT / "adapters" / (base+".pt")
    files = old["sources"].copy()
    for module in ("stage_view_"+course, "stage_view_refit"):
        files.setdefault(module+".py", digest(ROOT/(module+".py")))

    def check():
        if digest(start_from) != old["sha256"] or any(digest(ROOT / f) != h for f, h in files.items()):
            raise ValueError("changed parent, features or course")

    check()
    data = import_module(".stage_view_"+course, __package__)
    state = torch.load(start_from, map_location="cpu", weights_only=True)
    if state["schema"] != SCHEMA:
        raise ValueError("incompatible parent")
    torch.manual_seed(seed)
    r = Random(seed)
    net = Encoder()
    net.load_state_dict(state["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00007)
    deny = data.excluded()
    counts, seen, start, h, history = Counter(), set(), monotonic(), sha256(), []
    for i in range(1, steps + 1):
        rows = data.examples(r, batch, deny)
        if len(rows) != batch:
            raise ValueError("batch length")
        stamp(h, rows)
        counts.update(k for _, _, k in rows)
        seen.update(data.key(ex.text) for ex, _, _ in rows)
        loss = loss_for(net, rows)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        decay.step()
        if i in (1, steps) or i % 250 == 0:
            history.append(dict(step=i, loss=round(loss.item(), 5), elapsed=round(monotonic()-start, 2)))
            print(name, history[-1], flush=True)
    check()
    if seen & deny:
        raise ValueError("overlap")
    with path.open("xb") as f:
        torch.save(dict(schema=SCHEMA, model=net.state_dict()), f)
    result = dict(checkpoint=path.name, sha256=digest(path), parent=base, parent_sha256=old["sha256"],
                  samples=dict(counts), steps=steps, batch=batch, seed=seed, unique=len(seen), course=course,
                  rate=rate, normalized_overlap=sorted(seen & deny), params=sum(p.numel() for p in net.parameters()),
                  sources=files, history=history, row_sha256=h.hexdigest(), excluded=len(deny),
                  scope="Synthetic state pairs, counting each state separately. Previous errors informed this curriculum.")
    with report.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--seed", type=int, default=415700)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--parent", default="b")
    parser.add_argument("--course", default="link")
    parser.add_argument("--rate", type=float, default=.00112)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(**vars(parser.parse_args()))
