"""Continue the shared sentence reader with learned evidence-conditioned repairs."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from time import monotonic

import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .listening import CUES, EVENTS
from .listening_edits import MOVES, NAME, PARENT, SCHEMA, EditEncoder
from .listening_edits_data import blocks
from .listening_joint import JOINT, LABELS
from .listening_joint_fit import archive, update
from .listening_spoken import FILES_USED
from .neural_dialogue import restore
from .quantity_net import code

FILES = (*FILES_USED, "listening_edits.py", "listening_edits_data.py", "listening_edits_fit.py")


def parent_corpus():
    m = json.loads((ROOT / "results" / ("train_" + PARENT + ".json")).read_text("utf8"))
    if m["sha256"] != digest(ROOT / "adapters" / m["checkpoint"]):
        raise ValueError("changed parent")
    spec = m["teacher"]
    x, y, z = archive(*[spec[k] for k in ("start", "stop", "seed", "through")])
    if spec != z:
        raise ValueError("teacher snapshot changed")
    return m, x, y


def record(h, rows):
    update(h, [(e, k) for e, k, *_ in rows])
    h.update((json.dumps([r[2:] for r in rows]) + "\n").encode())


def loss(model, rows):
    ex, timing, old, move, after = zip(*rows, strict=True)
    ids = code([x.text for x in ex])
    before = torch.tensor([EVENTS.index(x) for x in old])
    cue, ptr, when, edits, facts = model.multi(*ids, before)

    def ce(p, vocab, labels):
        y = torch.tensor([vocab.index(x) if x else -100 for x in labels])
        per = F.cross_entropy(p, y, label_smoothing=0.003, reduction="none")
        return per.sum() / y.ne(-100).sum().clamp_min(1)

    intervals = torch.tensor([(x.start, x.stop) if x.supervise else (-100, -100) for x in ex])
    bounds = F.cross_entropy(ptr.flatten(0, 1), intervals.flatten(), reduction="none").reshape_as(
        intervals
    )
    supervised = (
        ce(cue, CUES, [x.label for x in ex])
        + 0.62 * ce(when, LABELS, timing)
        + (bounds * torch.where(intervals > 0, 3.0, 0.24)).mean()
    )
    return supervised + 0.83 * ce(edits, MOVES, move) + 0.55 * ce(facts, EVENTS, after)


def train(tag, steps=5200, seed=341209, width=48):
    if not tag.isalnum() or steps < 1:
        raise ValueError("bad options")
    name = NAME + tag
    path = ROOT / "adapters" / (name + ".pt")
    log = ROOT / "results" / ("train_" + name + ".json")
    if path.exists() or log.exists():
        raise FileExistsError(name)
    sources = {p: digest(ROOT / p) for p in FILES}
    torch.manual_seed(seed)
    parent, samples, protected = parent_corpus()
    ck = restore(PARENT)
    if ck["schema"] != JOINT:
        raise ValueError("wrong base")
    model = EditEncoder.transfer(ck["reader"]).train()
    model.words.requires_grad_(False)
    fast = (
        list(model.fuse.parameters())
        + list(model.memory.parameters())
        + list(model.meaning.parameters())
    )
    slow = [x for x in model.parameters() if x.requires_grad and not any(x is p for p in fast)]
    params = fast + slow
    opt = torch.optim.AdamW([dict(params=fast), dict(params=slow)], weight_decay=0.008)
    data = blocks(seed, width, samples, protected)
    counter = Counter()
    logbook = []
    start = monotonic()
    h = sha256()
    for i in range(1, steps + 1):
        batch = next(data)
        record(h, batch)
        counter.update(k for _, _, _, k, _ in batch)
        rate = (0.06 + 0.94 * (1 + math.cos(math.pi * i / steps)) * 0.5) * min(1.0, 0.26 + i / 110)
        opt.param_groups[0]["lr"] = rate * 0.0016
        opt.param_groups[1]["lr"] = rate * 0.00037
        opt.zero_grad(set_to_none=True)
        value = loss(model, batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i % 400 == 0 or i == steps:
            logbook.append(
                dict(step=i, loss=round(float(value.detach()), 5), seconds=round(monotonic() - start, 2))
            )
            print(name, logbook[-1], flush=True)
    if parent["sha256"] != digest(ROOT / "adapters" / parent["checkpoint"]) or any(
        digest(ROOT / p) != v for p, v in sources.items()
    ):
        raise ValueError("materials changed")
    with path.open("xb") as file:
        torch.save(
            dict(
                schema=SCHEMA, reader=model.state_dict(), link=ck["link"], history_sha256=h.hexdigest()
            ),
            file,
        )
    meta = dict(
        tag=tag,
        seed=seed,
        width=width,
        steps=steps,
        teacher=parent["teacher"],
        sha256=digest(path),
        parent=PARENT,
        parent_sha256=parent["sha256"],
        checkpoint=path.name,
        parameters=sum(p.numel() for p in params),
        sources=sources,
        row_sha256=h.hexdigest(),
        history=logbook,
        exposure=counter,
        scope="Classify an operation and its grounded outcome from a new observation and one previously selected outcome. No free language quality score.",
    )
    with log.open("x", encoding="utf8") as out:
        json.dump(meta, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=5200)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--seed", type=int, default=341209)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
