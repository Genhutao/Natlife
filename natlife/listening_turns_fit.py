"""Continue an edit reader on question/statement minimal pairs plus replay."""

import argparse
import json
from hashlib import sha256
from time import monotonic

import torch

from .concept_train import ROOT
from .continual import digest
from .listening_edits import NAME, SCHEMA, load
from .listening_edits_fit import FILES, loss, parent_corpus, record
from .listening_turns import blocks

EXTRA = ("listening_turns.py", "listening_turns_fit.py")
BASE = NAME + "b1"


def sources():
    return {f: digest(ROOT / f) for f in (*FILES, *EXTRA)}


def read():
    data, samples, reserved = parent_corpus()
    base = json.loads((ROOT / "results" / ("train_" + BASE + ".json")).read_text("utf8"))
    if (
        base["sha256"] != digest(ROOT / "adapters" / (BASE + ".pt"))
        or base["parent_sha256"] != data["sha256"]
        or any(digest(ROOT / k) != v for k, v in base["sources"].items())
    ):
        raise ValueError("previous fit changed")
    return base, samples, reserved


def train(tag, steps, width, seed):
    if not tag.isalnum() or steps < 1:
        raise ValueError("invalid run")
    name = NAME + tag
    out = ROOT / "adapters" / (name + ".pt")
    log = ROOT / "results" / ("train_" + name + ".json")
    if out.exists() or log.exists():
        raise FileExistsError(name)
    files = sources()
    base, samples, reserved = read()
    torch.manual_seed(seed)
    prev = load(BASE)
    model = prev.reader.train()
    model.words.requires_grad_(False)
    fast = (
        list(model.fuse.parameters())
        + list(model.memory.parameters())
        + list(model.meaning.parameters())
    )
    slow = [p for p in model.parameters() if p.requires_grad and not any(p is t for t in fast)]
    opt = torch.optim.AdamW([dict(params=fast), dict(params=slow)], weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=(0.00085, 0.00026),
        total_steps=steps,
        pct_start=0.12,
        div_factor=6.0,
        final_div_factor=5.0,
    )
    stream = blocks(seed, width, samples, reserved)
    begin = monotonic()
    history = []
    h = sha256()
    for i in range(1, steps + 1):
        batch = next(stream)
        record(h, batch)
        opt.zero_grad(set_to_none=True)
        value = loss(model, batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(fast + slow, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if i % 300 == 0 or i == steps:
            history.append(
                dict(step=i, seconds=round(monotonic() - begin, 2), loss=round(float(value.detach()), 5))
            )
            print(name, history[-1], flush=True)
    if sources() != files or digest(ROOT / "adapters" / (BASE + ".pt")) != base["sha256"]:
        raise ValueError("training source changed")
    with out.open("xb") as f:
        torch.save(
            dict(
                schema=SCHEMA,
                reader=model.state_dict(),
                link=prev.link.state_dict(),
                history_sha256=h.hexdigest(),
            ),
            f,
        )
    details = dict(
        tag=tag,
        seed=seed,
        width=width,
        steps=steps,
        sources=files,
        history=history,
        row_sha256=h.hexdigest(),
        parent=BASE,
        parent_sha256=base["sha256"],
        checkpoint=out.name,
        sha256=digest(out),
        parameters=sum(p.numel() for p in fast + slow),
        teacher=base["teacher"],
        scope="Statement and question variants plus original event and repair material. No independent dialogue grade.",
    )
    with log.open("x", encoding="utf8") as f:
        json.dump(details, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--steps", type=int, default=3400)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--seed", type=int, default=526993)
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
